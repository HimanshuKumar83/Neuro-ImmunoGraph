"""Pure-Python conflict classifier for context-qualified assertions (Section 6.4).

No LLM is used. Comparable pairs are assertions sharing
``(subject_id, predicate, object_id, comparator)`` across **different PMIDs**.
Pairs from the same PMID are counted separately as ``within_study`` and never
reported as cross-study conflicts.

Polarity relations:
- ``concordant``: identical polarity (case-insensitive)
- ``opposing``: ``{increased, decreased}`` or ``{positive, negative}``
- ``non_concordant``: any other differing polarity pair (e.g. ``no_change`` vs ``increased``)

Qualifier comparison (for each of ``sample_matrix``, ``assay_platform``,
``disease_phase``, ``disease_subtype``):
- ``equal_not_reported``: both are ``not_reported``
- ``unknown``: exactly one side is ``not_reported``
- ``equal_reported``: both reported and equal (case-insensitive)
- ``differ_both_reported``: both reported and different (case-insensitive)

Classification precedence (applied strictly in this order):
1. Concordant polarity -> ``concordant``
2. Not concordant and >= 1 qualifier is ``differ_both_reported`` -> ``context_dependent``
3. Not concordant, no ``differ_both_reported``, and >= 1 qualifier is ``unknown`` or
   ``equal_not_reported`` -> ``unresolved``
4. Not concordant and all four qualifiers are ``equal_reported`` ->
   ``genuine_conflict`` if ``opposing``, else ``genuine_nonconcordant``
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shlex
import sqlite3
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

from src.evaluate_extraction import (
    QUALIFIERS,
    NormalizedAssertion,
    _resolve_split_pmids,
    load_gold_csv,
    load_predictions_jsonl,
)
from src.ledger import append_ledger, load_config
from src.normalize import load_aliases

REVIEW_PUB_TYPES = {"Review", "Systematic Review", "Meta-Analysis"}

PAIR_COLUMNS = [
    "pmid_a",
    "pmid_b",
    "subject_id",
    "predicate",
    "object_id",
    "comparator",
    "polarity_a",
    "polarity_b",
    "polarity_relation",
    "classification",
    "sample_matrix_cmp",
    "assay_platform_cmp",
    "disease_phase_cmp",
    "disease_subtype_cmp",
    "evidence_a",
    "evidence_b",
]

GROUP_COLUMNS = [
    "subject_id",
    "predicate",
    "object_id",
    "comparator",
    "n_assertions",
    "n_distinct_pmids",
    "n_non_review_pmids",
    "support_oppose_counts",
    "concordant_pairs",
    "context_dependent_pairs",
    "unresolved_pairs",
    "genuine_conflict_pairs",
    "genuine_nonconcordant_pairs",
]

REVIEW_COLUMNS = [
    "pair_index",
    "pmid_a",
    "pmid_b",
    "subject_id",
    "predicate",
    "object_id",
    "comparator",
    "polarity_a",
    "polarity_b",
    "classification",
    "evidence_a",
    "evidence_b",
    "human_label",
    "notes",
]


def compare_qualifier(val_a: str, val_b: str) -> str:
    """Compare a single qualifier between two assertions."""
    a = (val_a or "not_reported").strip().lower()
    b = (val_b or "not_reported").strip().lower()
    nr_a = a == "not_reported" or a == ""
    nr_b = b == "not_reported" or b == ""

    if nr_a and nr_b:
        return "equal_not_reported"
    if nr_a or nr_b:
        return "unknown"
    if a == b:
        return "equal_reported"
    return "differ_both_reported"


def polarity_relation(pol_a: str, pol_b: str) -> str:
    """Return ``'concordant'``, ``'opposing'``, or ``'non_concordant'``."""
    a = pol_a.strip().lower()
    b = pol_b.strip().lower()
    if a == b:
        return "concordant"
    pair = {a, b}
    if pair == {"increased", "decreased"} or pair == {"positive", "negative"}:
        return "opposing"
    return "non_concordant"


def classify_pair(a: NormalizedAssertion, b: NormalizedAssertion) -> tuple[str, str, dict[str, str]]:
    """Classify a cross-study comparable pair ``(a, b)``.

    Returns ``(classification, polarity_rel, qualifier_comparisons)``.
    """
    pol_rel = polarity_relation(a.polarity, b.polarity)
    q_cmp = {q: compare_qualifier(getattr(a, q), getattr(b, q)) for q in QUALIFIERS}

    if pol_rel == "concordant":
        return "concordant", pol_rel, q_cmp

    statuses = set(q_cmp.values())
    if "differ_both_reported" in statuses:
        return "context_dependent", pol_rel, q_cmp
    if "unknown" in statuses or "equal_not_reported" in statuses:
        return "unresolved", pol_rel, q_cmp
    if pol_rel == "opposing":
        return "genuine_conflict", pol_rel, q_cmp
    return "genuine_nonconcordant", pol_rel, q_cmp


def _load_pub_types(db_path: Optional[str | Path]) -> dict[str, set[str]]:
    if not db_path or not Path(db_path).exists():
        return {}
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute("SELECT pmid, pub_types FROM raw_abstracts").fetchall()
        return {
            str(pmid): {t.strip() for t in (pt or "").split("|") if t.strip()}
            for pmid, pt in rows
        }
    finally:
        con.close()


def analyze_conflicts(
    assertions: list[NormalizedAssertion],
    pub_types_by_pmid: Optional[dict[str, set[str]]] = None,
    seed: int = 42,
    review_sample_size: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run conflict classification, group aggregation, ablation, and review sampling."""
    pub_types_by_pmid = pub_types_by_pmid or {}

    valid: list[NormalizedAssertion] = []
    skipped_unnormalized = 0
    for a in assertions:
        if a.subject_id is None or a.object_id is None:
            skipped_unnormalized += 1
            continue
        valid.append(a)

    groups: dict[tuple[str, str, str, str], list[NormalizedAssertion]] = defaultdict(list)
    for a in valid:
        key = (
            a.subject_id or "",
            a.predicate.upper(),
            a.object_id or "",
            a.comparator.lower(),
        )
        groups[key].append(a)

    pair_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    within_study_count = 0

    for key in sorted(groups.keys()):
        subj_id, pred, obj_id, comp = key
        items = sorted(groups[key], key=lambda x: x.pmid)
        group_class_counts: Counter[str] = Counter()

        # Non-review distinct PMIDs per polarity
        pol_pmids: dict[str, set[str]] = defaultdict(set)
        all_pmids = {x.pmid for x in items}
        non_review_pmids: set[str] = set()
        for x in items:
            ptypes = pub_types_by_pmid.get(x.pmid, set())
            if not (ptypes & REVIEW_PUB_TYPES):
                non_review_pmids.add(x.pmid)
                pol_pmids[x.polarity.lower()].add(x.pmid)

        for a, b in combinations(items, 2):
            if a.pmid == b.pmid:
                within_study_count += 1
                continue
            cls, pol_rel, q_cmp = classify_pair(a, b)
            class_counts[cls] += 1
            group_class_counts[cls] += 1
            pair_rows.append(
                {
                    "pmid_a": a.pmid,
                    "pmid_b": b.pmid,
                    "subject_id": subj_id,
                    "predicate": pred,
                    "object_id": obj_id,
                    "comparator": comp,
                    "polarity_a": a.polarity.lower(),
                    "polarity_b": b.polarity.lower(),
                    "polarity_relation": pol_rel,
                    "classification": cls,
                    "sample_matrix_cmp": q_cmp["sample_matrix"],
                    "assay_platform_cmp": q_cmp["assay_platform"],
                    "disease_phase_cmp": q_cmp["disease_phase"],
                    "disease_subtype_cmp": q_cmp["disease_subtype"],
                    "evidence_a": a.evidence_sentence,
                    "evidence_b": b.evidence_sentence,
                }
            )

        support_oppose = {pol: len(pmids) for pol, pmids in sorted(pol_pmids.items())}
        group_rows.append(
            {
                "subject_id": subj_id,
                "predicate": pred,
                "object_id": obj_id,
                "comparator": comp,
                "n_assertions": len(items),
                "n_distinct_pmids": len(all_pmids),
                "n_non_review_pmids": len(non_review_pmids),
                "support_oppose_counts": json.dumps(support_oppose),
                "concordant_pairs": group_class_counts["concordant"],
                "context_dependent_pairs": group_class_counts["context_dependent"],
                "unresolved_pairs": group_class_counts["unresolved"],
                "genuine_conflict_pairs": group_class_counts["genuine_conflict"],
                "genuine_nonconcordant_pairs": group_class_counts["genuine_nonconcordant"],
            }
        )

    total_cross_study = len(pair_rows)
    flagged = [r for r in pair_rows if r["classification"] != "concordant"]
    genuine_total = class_counts["genuine_conflict"] + class_counts["genuine_nonconcordant"]

    summary = {
        "n_input_assertions": len(assertions),
        "n_normalized_assertions": len(valid),
        "n_skipped_unnormalized": skipped_unnormalized,
        "n_groups": len(group_rows),
        "n_cross_study_pairs": total_cross_study,
        "n_within_study_pairs_excluded": within_study_count,
        "context_aware_counts": {
            "concordant": class_counts["concordant"],
            "context_dependent": class_counts["context_dependent"],
            "unresolved": class_counts["unresolved"],
            "genuine_conflict": class_counts["genuine_conflict"],
            "genuine_nonconcordant": class_counts["genuine_nonconcordant"],
        },
        "ablation": {
            "qualifier_blind_flagged_conflicts": len(flagged),
            "context_aware_genuine_conflicts": genuine_total,
            "context_dependent_explained": class_counts["context_dependent"],
            "unresolved_due_to_missing_context": class_counts["unresolved"],
        },
    }

    rng = random.Random(seed)
    sample_n = min(review_sample_size, len(flagged))
    sampled = rng.sample(flagged, sample_n) if sample_n > 0 else []
    review_rows = [
        {
            "pair_index": idx + 1,
            "pmid_a": r["pmid_a"],
            "pmid_b": r["pmid_b"],
            "subject_id": r["subject_id"],
            "predicate": r["predicate"],
            "object_id": r["object_id"],
            "comparator": r["comparator"],
            "polarity_a": r["polarity_a"],
            "polarity_b": r["polarity_b"],
            "classification": r["classification"],
            "evidence_a": r["evidence_a"],
            "evidence_b": r["evidence_b"],
            "human_label": "",
            "notes": "",
        }
        for idx, r in enumerate(sampled)
    ]

    return pair_rows, group_rows, summary, review_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Python conflict classifier (Section 6.4).")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--gold", help="Gold CSV path")
    src_grp.add_argument("--pred", help="Extraction JSONL path")
    ap.add_argument("--aliases", default="data/aliases.yaml")
    ap.add_argument("--db", default="corpus.db", help="Optional SQLite DB for review pub_types")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--review-n", type=int, default=20)
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    seed = int(cfg.get("seed", 42))
    index = load_aliases(args.aliases)
    allowed_pmids = _resolve_split_pmids(args.db, args.split) if args.split else None

    if args.gold:
        by_pmid, _ = load_gold_csv(args.gold, index, allowed_pmids=allowed_pmids)
    else:
        by_pmid, _, _ = load_predictions_jsonl(
            args.pred, index, split=args.split, allowed_pmids=allowed_pmids
        )

    all_assertions = [a for items in by_pmid.values() for a in items]
    pub_types = _load_pub_types(args.db)

    pair_rows, group_rows, summary, review_rows = analyze_conflicts(
        all_assertions, pub_types_by_pmid=pub_types, seed=seed, review_sample_size=args.review_n
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_csv = out_dir / "conflict_pairs.csv"
    groups_csv = out_dir / "conflict_groups.csv"
    summary_json = out_dir / "conflict_summary.json"
    review_csv = out_dir / "conflict_review.csv"

    with open(pairs_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS)
        w.writeheader()
        w.writerows(pair_rows)

    with open(groups_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GROUP_COLUMNS)
        w.writeheader()
        w.writerows(group_rows)

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(review_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(review_rows)

    if not args.no_ledger:
        cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
        ledger_path = cfg.get("paths", {}).get("ledger_csv", "results/evidence_ledger.csv")
        n_pairs = summary["n_cross_study_pairs"]
        for cls_name, count in summary["context_aware_counts"].items():
            append_ledger(
                claim_id=f"RQ2_conflict_{cls_name}",
                metric=f"count_{cls_name}",
                value=count,
                n=n_pairs,
                source_file=str(summary_json),
                command=cmd_str,
                ledger_path=ledger_path,
            )

    print(
        f"Conflicts analyzed: {summary['n_cross_study_pairs']} cross-study pairs "
        f"(within_study excluded={summary['n_within_study_pairs_excluded']}), "
        f"counts={summary['context_aware_counts']}"
    )


if __name__ == "__main__":
    main()
