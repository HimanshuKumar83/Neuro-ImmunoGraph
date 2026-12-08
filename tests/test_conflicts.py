"""Tests for src/conflicts.py and src/score_conflict_review.py (SYNTHETIC)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from src.conflicts import analyze_conflicts, classify_pair, compare_qualifier, polarity_relation
from src.evaluate_extraction import NormalizedAssertion
from src.score_conflict_review import score_review_csv


def _make_assertion(
    pmid: str,
    polarity: str = "increased",
    matrix: str = "CSF",
    assay: str = "ELISA",
    phase: str = "relapse",
    subtype: str = "RRMS",
    subject_id: str = "IL-6",
    object_id: str = "MS",
    predicate: str = "LEVEL_CHANGE_IN",
    comparator: str = "healthy_controls",
) -> NormalizedAssertion:
    return NormalizedAssertion(
        pmid=pmid,
        subject_raw=subject_id,
        object_raw=object_id,
        subject_id=subject_id,
        object_id=object_id,
        subject_type="Cytokine",
        object_type="Disease",
        predicate=predicate,
        polarity=polarity,
        comparator=comparator,
        sample_matrix=matrix,
        assay_platform=assay,
        disease_phase=phase,
        disease_subtype=subtype,
        evidence_sentence=f"SYNTHETIC evidence from {pmid} ({polarity}, {matrix}).",
    )


def test_qualifier_and_polarity_helpers() -> None:
    assert compare_qualifier("CSF", "csf") == "equal_reported"
    assert compare_qualifier("not_reported", "not_reported") == "equal_not_reported"
    assert compare_qualifier("CSF", "not_reported") == "unknown"
    assert compare_qualifier("CSF", "serum") == "differ_both_reported"

    assert polarity_relation("increased", "increased") == "concordant"
    assert polarity_relation("increased", "decreased") == "opposing"
    assert polarity_relation("positive", "negative") == "opposing"
    assert polarity_relation("increased", "no_change") == "non_concordant"


def test_classification_precedence_all_classes() -> None:
    # 1. Concordant even if qualifiers differ
    a1 = _make_assertion("SYN_P1", polarity="increased", matrix="CSF")
    a2 = _make_assertion("SYN_P2", polarity="increased", matrix="serum")
    assert classify_pair(a1, a2)[0] == "concordant"

    # 2. Differing polarity + differ_both_reported + unknown -> context_dependent beats unresolved
    b1 = _make_assertion("SYN_P1", polarity="increased", matrix="CSF", phase="not_reported")
    b2 = _make_assertion("SYN_P2", polarity="decreased", matrix="serum", phase="relapse")
    assert classify_pair(b1, b2)[0] == "context_dependent"

    # 3. Differing polarity + unknown or equal_not_reported (no differ_both_reported) -> unresolved
    c1 = _make_assertion("SYN_P1", polarity="increased", matrix="CSF", phase="not_reported")
    c2 = _make_assertion("SYN_P2", polarity="decreased", matrix="CSF", phase="relapse")
    assert classify_pair(c1, c2)[0] == "unresolved"

    c3 = _make_assertion("SYN_P3", polarity="decreased", matrix="CSF", phase="not_reported")
    assert classify_pair(c1, c3)[0] == "unresolved"

    # 4a. All 4 equal_reported + opposing -> genuine_conflict
    d1 = _make_assertion("SYN_P1", polarity="increased")
    d2 = _make_assertion("SYN_P2", polarity="decreased")
    assert classify_pair(d1, d2)[0] == "genuine_conflict"

    # 4b. All 4 equal_reported + non_concordant -> genuine_nonconcordant
    e1 = _make_assertion("SYN_P1", polarity="increased")
    e2 = _make_assertion("SYN_P2", polarity="no_change")
    assert classify_pair(e1, e2)[0] == "genuine_nonconcordant"


def test_same_pmid_exclusion_ablation_and_review_export() -> None:
    assertions = [
        _make_assertion("SYN_1", polarity="increased", matrix="CSF"),
        _make_assertion("SYN_1", polarity="no_change", matrix="serum"),  # same PMID -> within_study
        _make_assertion("SYN_2", polarity="decreased", matrix="CSF"),  # vs SYN_1(CSF)=genuine_conflict, vs SYN_1(serum)=context_dependent
        _make_assertion("SYN_3_REV", polarity="decreased", matrix="CSF"),  # review paper
    ]
    pub_types = {
        "SYN_1": {"Journal Article"},
        "SYN_2": {"Journal Article"},
        "SYN_3_REV": {"Review"},
    }
    pairs, groups, summary, review = analyze_conflicts(
        assertions, pub_types_by_pmid=pub_types, seed=42, review_sample_size=20
    )

    assert summary["n_within_study_pairs_excluded"] == 1
    assert summary["n_cross_study_pairs"] == 5
    # Non-review PMIDs: SYN_1 (increased, no_change), SYN_2 (decreased) -> 2 non-review PMIDs
    assert len(groups) == 1
    assert groups[0]["n_non_review_pmids"] == 2
    support_oppose = json.loads(groups[0]["support_oppose_counts"])
    assert support_oppose == {"decreased": 1, "increased": 1, "no_change": 1}

    # Ablation check
    assert summary["ablation"]["qualifier_blind_flagged_conflicts"] >= summary["ablation"]["context_aware_genuine_conflicts"]
    assert len(review) == summary["ablation"]["qualifier_blind_flagged_conflicts"]
    assert all(r["human_label"] == "" for r in review)


def test_score_conflict_review(tmp_path: Path) -> None:
    review_csv = tmp_path / "conflict_review.csv"
    with open(review_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_index", "human_label"])
        w.writeheader()
        w.writerow({"pair_index": 1, "human_label": "genuine"})
        w.writerow({"pair_index": 2, "human_label": "context_dependent"})
        w.writerow({"pair_index": 3, "human_label": "context_dependent"})
        w.writerow({"pair_index": 4, "human_label": ""})

    res = score_review_csv(review_csv)
    assert res["n_labeled"] == 3
    assert res["n_unlabeled"] == 1
    assert res["counts"]["genuine"] == 1
    assert res["counts"]["context_dependent"] == 2
    assert round(res["shares"]["context_dependent"], 4) == round(2 / 3, 4)


def test_conflicts_cli_on_synthetic_fixture(tmp_path: Path) -> None:
    out_dir = tmp_path / "res"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.conflicts",
            "--gold",
            "tests/fixtures/synthetic_gold.csv",
            "--out-dir",
            str(out_dir),
            "--no-ledger",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Conflicts analyzed:" in proc.stdout
    assert (out_dir / "conflict_pairs.csv").exists()
    assert (out_dir / "conflict_groups.csv").exists()
    assert (out_dir / "conflict_summary.json").exists()
    assert (out_dir / "conflict_review.csv").exists()
