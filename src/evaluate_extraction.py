"""Extraction evaluation for NeuroImmunoGraph (Section 6.2).

Evaluates predicted assertions (from JSONL) against human-annotated gold
assertions (from CSV) using per-abstract one-to-one matching at three levels:
- L1 (entity-pair): ``normalize(subject)`` and ``normalize(object)`` both
  resolve to non-None canonical IDs and match.
- L2 (relation): L1 + identical ``predicate`` and ``polarity`` (case-insensitive).
- L3 (full): L2 + identical ``sample_matrix``, ``assay_platform``,
  ``disease_phase``, and ``disease_subtype`` (case-insensitive).

Gold rows with ``predicate == "NONE"`` represent abstracts with no extractable
findings; any predicted assertion on such an abstract is a False Positive.

Uncertainty is quantified via 95% percentile bootstrap confidence intervals
resampling **abstracts** (not individual assertions) with a fixed seed.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from src.ledger import append_ledger, load_config
from src.normalize import AliasIndex, canonicalize_surface, load_aliases

QUALIFIERS = ("sample_matrix", "assay_platform", "disease_phase", "disease_subtype")
ALL_CONTEXT_FIELDS = ("comparator", *QUALIFIERS)


@dataclass
class NormalizedAssertion:
    pmid: str
    subject_raw: str
    object_raw: str
    subject_id: Optional[str]
    object_id: Optional[str]
    subject_type: str
    object_type: str
    predicate: str
    polarity: str
    comparator: str
    sample_matrix: str
    assay_platform: str
    disease_phase: str
    disease_subtype: str
    evidence_sentence: str
    evidence_verbatim: Optional[bool] = None
    raw_dict: Optional[dict[str, Any]] = None


def _clean_str(val: Any, default: str = "not_reported") -> str:
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def _norm_entity(
    name: str, entity_type: str, index: AliasIndex
) -> Optional[str]:
    return index.normalize(name, entity_type=entity_type) or index.normalize(name)


def load_gold_csv(
    gold_path: str | Path,
    index: AliasIndex,
    allowed_pmids: Optional[set[str]] = None,
) -> tuple[dict[str, list[NormalizedAssertion]], int]:
    """Load gold assertions grouped by PMID.

    Returns ``(by_pmid, unmatched_entity_count)``.
    Abstracts with ``predicate == 'NONE'`` are present in ``by_pmid`` with ``[]``.
    """
    p = Path(gold_path)
    if not p.exists() or p.stat().st_size == 0:
        raise SystemExit(f"Gold file missing or empty: {p}")

    by_pmid: dict[str, list[NormalizedAssertion]] = {}
    unmatched = 0
    row_count = 0

    with open(p, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            pmid = _clean_str(row.get("pmid"), default="")
            if not pmid:
                continue
            if allowed_pmids is not None and pmid not in allowed_pmids:
                continue

            by_pmid.setdefault(pmid, [])
            pred = _clean_str(row.get("predicate"), default="")
            if pred.upper() == "NONE":
                continue

            subj_raw = _clean_str(row.get("subject"), default="")
            obj_raw = _clean_str(row.get("object"), default="")
            subj_type = _clean_str(row.get("subject_type"), default="")
            obj_type = _clean_str(row.get("object_type"), default="")

            subj_id = _norm_entity(subj_raw, subj_type, index)
            obj_id = _norm_entity(obj_raw, obj_type, index)
            if subj_id is None:
                unmatched += 1
            if obj_id is None:
                unmatched += 1

            by_pmid[pmid].append(
                NormalizedAssertion(
                    pmid=pmid,
                    subject_raw=subj_raw,
                    object_raw=obj_raw,
                    subject_id=subj_id,
                    object_id=obj_id,
                    subject_type=subj_type,
                    object_type=obj_type,
                    predicate=pred,
                    polarity=_clean_str(row.get("polarity"), default=""),
                    comparator=_clean_str(row.get("comparator")),
                    sample_matrix=_clean_str(row.get("sample_matrix")),
                    assay_platform=_clean_str(row.get("assay_platform")),
                    disease_phase=_clean_str(row.get("disease_phase")),
                    disease_subtype=_clean_str(row.get("disease_subtype")),
                    evidence_sentence=_clean_str(row.get("evidence_sentence"), default=""),
                    raw_dict=dict(row),
                )
            )

    if row_count == 0 or not by_pmid:
        raise SystemExit(f"No gold rows found in {p} (after split filter).")

    return by_pmid, unmatched


def load_predictions_jsonl(
    jsonl_path: str | Path,
    index: AliasIndex,
    split: Optional[str] = None,
    allowed_pmids: Optional[set[str]] = None,
) -> tuple[dict[str, list[NormalizedAssertion]], int, dict[str, int]]:
    """Load predicted assertions from extraction JSONL grouped by PMID.

    Returns ``(by_pmid, unmatched_entity_count, schema_stats)``.
    """
    p = Path(jsonl_path)
    if not p.exists() or p.stat().st_size == 0:
        raise SystemExit(f"Extraction JSONL missing or empty: {p}")

    by_pmid: dict[str, list[NormalizedAssertion]] = {}
    unmatched = 0
    total_valid = 0
    total_errors = 0
    verbatim_true = 0
    verbatim_total = 0

    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if split and rec.get("split") and rec.get("split") != split:
                continue
            pmid = str(rec.get("pmid", "")).strip()
            if not pmid:
                continue
            if allowed_pmids is not None and pmid not in allowed_pmids:
                continue

            by_pmid.setdefault(pmid, [])
            errs = rec.get("errors") or []
            total_errors += len(errs)

            for item in rec.get("assertions") or []:
                total_valid += 1
                subj_raw = _clean_str(item.get("subject"), default="")
                obj_raw = _clean_str(item.get("object"), default="")
                subj_type = _clean_str(item.get("subject_type"), default="")
                obj_type = _clean_str(item.get("object_type"), default="")

                subj_id = _norm_entity(subj_raw, subj_type, index)
                obj_id = _norm_entity(obj_raw, obj_type, index)
                if subj_id is None:
                    unmatched += 1
                if obj_id is None:
                    unmatched += 1

                ev_verb = item.get("evidence_verbatim")
                if ev_verb is not None:
                    verbatim_total += 1
                    if bool(ev_verb):
                        verbatim_true += 1

                by_pmid[pmid].append(
                    NormalizedAssertion(
                        pmid=pmid,
                        subject_raw=subj_raw,
                        object_raw=obj_raw,
                        subject_id=subj_id,
                        object_id=obj_id,
                        subject_type=subj_type,
                        object_type=obj_type,
                        predicate=_clean_str(item.get("predicate"), default=""),
                        polarity=_clean_str(item.get("polarity"), default=""),
                        comparator=_clean_str(item.get("comparator")),
                        sample_matrix=_clean_str(item.get("sample_matrix")),
                        assay_platform=_clean_str(item.get("assay_platform")),
                        disease_phase=_clean_str(item.get("disease_phase")),
                        disease_subtype=_clean_str(item.get("disease_subtype")),
                        evidence_sentence=_clean_str(item.get("evidence_sentence"), default=""),
                        evidence_verbatim=ev_verb,
                        raw_dict=dict(item),
                    )
                )

    stats = {
        "valid_assertions": total_valid,
        "rejected_assertions": total_errors,
        "verbatim_true": verbatim_true,
        "verbatim_total": verbatim_total,
    }
    return by_pmid, unmatched, stats


def _surface_fallback_key(raw_name: str) -> str:
    """Canonicalized surface string for fallback matching when both names are unnormalized.

    Strips possessive ``'s`` (e.g. ``Behçet's disease`` -> ``behcet disease``)
    after Unicode diacritic folding and punctuation stripping.
    """
    cleaned = re.sub(r"['’]s\b", "", raw_name, flags=re.IGNORECASE)
    return canonicalize_surface(cleaned)


def _entity_matches(
    g_id: Optional[str],
    g_raw: str,
    p_id: Optional[str],
    p_raw: str,
) -> tuple[bool, bool]:
    """Return ``(matched, used_surface_fallback)`` for one entity slot."""
    if g_id is not None and p_id is not None:
        return g_id == p_id, False
    if g_id is None and p_id is None:
        gk = _surface_fallback_key(g_raw)
        pk = _surface_fallback_key(p_raw)
        if gk and gk == pk:
            return True, True
    return False, False


def _matches_l1_info(g: NormalizedAssertion, p: NormalizedAssertion) -> tuple[bool, bool]:
    s_ok, s_fb = _entity_matches(g.subject_id, g.subject_raw, p.subject_id, p.subject_raw)
    if not s_ok:
        return False, False
    o_ok, o_fb = _entity_matches(g.object_id, g.object_raw, p.object_id, p.object_raw)
    if not o_ok:
        return False, False
    return True, (s_fb or o_fb)


def _matches_l1(g: NormalizedAssertion, p: NormalizedAssertion) -> bool:
    return _matches_l1_info(g, p)[0]


def _matches_l2(g: NormalizedAssertion, p: NormalizedAssertion) -> bool:
    return (
        _matches_l1(g, p)
        and g.predicate.lower() == p.predicate.lower()
        and g.polarity.lower() == p.polarity.lower()
    )


def _matches_l3(g: NormalizedAssertion, p: NormalizedAssertion) -> bool:
    if not _matches_l2(g, p):
        return False
    return all(
        getattr(g, q).lower() == getattr(p, q).lower() for q in QUALIFIERS
    )


def match_abstract_one_to_one(
    gold_items: list[NormalizedAssertion],
    pred_items: list[NormalizedAssertion],
    matcher: Callable[[NormalizedAssertion, NormalizedAssertion], bool],
) -> tuple[list[tuple[NormalizedAssertion, NormalizedAssertion]], list[NormalizedAssertion], list[NormalizedAssertion]]:
    """Greedy one-to-one matching per abstract.

    Returns ``(matched_pairs, unmatched_preds_FP, unmatched_gold_FN)``.
    """
    used_pred: set[int] = set()
    matches: list[tuple[NormalizedAssertion, NormalizedAssertion]] = []
    fn_list: list[NormalizedAssertion] = []

    for g in gold_items:
        matched_idx: Optional[int] = None
        for idx, p in enumerate(pred_items):
            if idx in used_pred:
                continue
            if matcher(g, p):
                matched_idx = idx
                break
        if matched_idx is not None:
            used_pred.add(matched_idx)
            matches.append((g, pred_items[matched_idx]))
        else:
            fn_list.append(g)

    fp_list = [p for idx, p in enumerate(pred_items) if idx not in used_pred]
    return matches, fp_list, fn_list


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute micro-averaged precision, recall, and F1."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _per_abstract_counts(
    pmids: list[str],
    gold_by_pmid: dict[str, list[NormalizedAssertion]],
    pred_by_pmid: dict[str, list[NormalizedAssertion]],
    matcher: Callable[[NormalizedAssertion, NormalizedAssertion], bool],
) -> list[tuple[int, int, int]]:
    """Return ``[(tp, fp, fn), ...]`` aligned with ``pmids``."""
    out: list[tuple[int, int, int]] = []
    for pmid in pmids:
        g = gold_by_pmid.get(pmid, [])
        p = pred_by_pmid.get(pmid, [])
        m, fp_l, fn_l = match_abstract_one_to_one(g, p, matcher)
        out.append((len(m), len(fp_l), len(fn_l)))
    return out


def bootstrap_prf_ci(
    counts_per_abstract: list[tuple[int, int, int]],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """95% percentile bootstrap CIs resampling abstracts with replacement."""
    n = len(counts_per_abstract)
    if n == 0:
        return {
            "precision": (0.0, 0.0),
            "recall": (0.0, 0.0),
            "f1": (0.0, 0.0),
        }

    arr = np.asarray(counts_per_abstract, dtype=np.int64)
    rng = np.random.default_rng(seed)
    precs = np.empty(bootstrap_n, dtype=np.float64)
    recs = np.empty(bootstrap_n, dtype=np.float64)
    f1s = np.empty(bootstrap_n, dtype=np.float64)

    for b in range(bootstrap_n):
        idx = rng.integers(0, n, size=n)
        tp, fp, fn = arr[idx].sum(axis=0)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        precs[b] = p
        recs[b] = r
        f1s[b] = f

    return {
        "precision": (round(float(np.percentile(precs, 2.5)), 6), round(float(np.percentile(precs, 97.5)), 6)),
        "recall": (round(float(np.percentile(recs, 2.5)), 6), round(float(np.percentile(recs, 97.5)), 6)),
        "f1": (round(float(np.percentile(f1s, 2.5)), 6), round(float(np.percentile(f1s, 97.5)), 6)),
    }


def paired_bootstrap_f1_diff(
    counts_a: list[tuple[int, int, int]],
    counts_b: list[tuple[int, int, int]],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI on ``F1_A - F1_B`` over identical abstract resamples."""
    assert len(counts_a) == len(counts_b), "Paired bootstrap requires same abstract list"
    n = len(counts_a)
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    a = np.asarray(counts_a, dtype=np.int64)
    b = np.asarray(counts_b, dtype=np.int64)
    rng = np.random.default_rng(seed)
    diffs = np.empty(bootstrap_n, dtype=np.float64)

    for i in range(bootstrap_n):
        idx = rng.integers(0, n, size=n)
        tp_a, fp_a, fn_a = a[idx].sum(axis=0)
        tp_b, fp_b, fn_b = b[idx].sum(axis=0)
        p_a = tp_a / (tp_a + fp_a) if (tp_a + fp_a) > 0 else 0.0
        r_a = tp_a / (tp_a + fn_a) if (tp_a + fn_a) > 0 else 0.0
        f_a = 2.0 * p_a * r_a / (p_a + r_a) if (p_a + r_a) > 0 else 0.0

        p_b = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0.0
        r_b = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0.0
        f_b = 2.0 * p_b * r_b / (p_b + r_b) if (p_b + r_b) > 0 else 0.0
        diffs[i] = f_a - f_b

    return {
        "mean_diff": round(float(np.mean(diffs)), 6),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 6),
    }


def _evaluate_level_change_in_only(
    pmids: list[str],
    gold_by_pmid: dict[str, list[NormalizedAssertion]],
    pred_by_pmid: dict[str, list[NormalizedAssertion]],
    levels: dict[str, Callable[[NormalizedAssertion, NormalizedAssertion], bool]],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Secondary score restricted to ``LEVEL_CHANGE_IN`` gold and predicted assertions.

    Provides a fair comparison with the rule-based baseline, which only emits
    ``LEVEL_CHANGE_IN``.
    """
    gold_lc = {
        pmid: [a for a in gold_by_pmid.get(pmid, []) if a.predicate.upper() == "LEVEL_CHANGE_IN"]
        for pmid in pmids
    }
    pred_lc = {
        pmid: [a for a in pred_by_pmid.get(pmid, []) if a.predicate.upper() == "LEVEL_CHANGE_IN"]
        for pmid in pmids
    }
    out: dict[str, Any] = {
        "n_gold_assertions": sum(len(v) for v in gold_lc.values()),
        "n_pred_assertions": sum(len(v) for v in pred_lc.values()),
    }
    for lvl_name, matcher in levels.items():
        counts = _per_abstract_counts(pmids, gold_lc, pred_lc, matcher)
        tp = sum(c[0] for c in counts)
        fp = sum(c[1] for c in counts)
        fn = sum(c[2] for c in counts)
        prf = compute_prf(tp, fp, fn)
        cis = bootstrap_prf_ci(counts, bootstrap_n=bootstrap_n, seed=seed)
        out[lvl_name] = {**prf, "ci_95": cis}
    return out


def evaluate_system(
    gold_by_pmid: dict[str, list[NormalizedAssertion]],
    pred_by_pmid: dict[str, list[NormalizedAssertion]],
    gold_unmatched: int,
    pred_unmatched: int,
    schema_stats: dict[str, int],
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, list[tuple[int, int, int]]]]:
    """Run full L1/L2/L3, qualifier, coverage, over-claiming, and bootstrap evaluation."""
    pmids = sorted(gold_by_pmid.keys())
    levels = {"L1": _matches_l1, "L2": _matches_l2, "L3": _matches_l3}

    level_results: dict[str, Any] = {}
    level_counts: dict[str, list[tuple[int, int, int]]] = {}
    l2_matched_pairs: list[tuple[NormalizedAssertion, NormalizedAssertion]] = []
    error_rows: list[dict[str, str]] = []

    for lvl_name, matcher in levels.items():
        counts = _per_abstract_counts(pmids, gold_by_pmid, pred_by_pmid, matcher)
        level_counts[lvl_name] = counts
        tp = sum(c[0] for c in counts)
        fp = sum(c[1] for c in counts)
        fn = sum(c[2] for c in counts)
        prf = compute_prf(tp, fp, fn)
        cis = bootstrap_prf_ci(counts, bootstrap_n=bootstrap_n, seed=seed)
        level_results[lvl_name] = {**prf, "ci_95": cis}

    # Collect L1/L2 surface-fallback match counts and L2/qualifier error rows
    l1_surface_fallback = 0
    for pmid in pmids:
        l1_matches, _, _ = match_abstract_one_to_one(
            gold_by_pmid.get(pmid, []), pred_by_pmid.get(pmid, []), _matches_l1
        )
        l1_surface_fallback += sum(1 for g_m, p_m in l1_matches if _matches_l1_info(g_m, p_m)[1])

    for pmid in pmids:
        g_list = gold_by_pmid.get(pmid, [])
        p_list = pred_by_pmid.get(pmid, [])
        matches, fps, fns = match_abstract_one_to_one(g_list, p_list, _matches_l2)
        l2_matched_pairs.extend(matches)

        for fp in fps:
            error_rows.append(
                {
                    "pmid": pmid,
                    "error_type": "FP",
                    "gold_row": "",
                    "predicted_row": json.dumps(fp.raw_dict or {}, ensure_ascii=False),
                }
            )
        for fn in fns:
            error_rows.append(
                {
                    "pmid": pmid,
                    "error_type": "FN",
                    "gold_row": json.dumps(fn.raw_dict or {}, ensure_ascii=False),
                    "predicted_row": "",
                }
            )
        for g_m, p_m in matches:
            if not _matches_l3(g_m, p_m):
                error_rows.append(
                    {
                        "pmid": pmid,
                        "error_type": "qualifier_mismatch",
                        "gold_row": json.dumps(g_m.raw_dict or {}, ensure_ascii=False),
                        "predicted_row": json.dumps(p_m.raw_dict or {}, ensure_ascii=False),
                    }
                )

    # Normalization accuracy on position-paired assertions
    pos_pairs = 0
    pos_both_match = 0
    for pmid in pmids:
        g_list = gold_by_pmid.get(pmid, [])
        p_list = pred_by_pmid.get(pmid, [])
        for g_item, p_item in zip(g_list, p_list):
            pos_pairs += 1
            if (
                g_item.subject_id is not None
                and g_item.object_id is not None
                and g_item.subject_id == p_item.subject_id
                and g_item.object_id == p_item.object_id
            ):
                pos_both_match += 1

    norm_acc = pos_both_match / pos_pairs if pos_pairs > 0 else 0.0

    # Qualifier accuracy and over-claiming on L2-matched pairs
    qualifier_accuracy: dict[str, Optional[float]] = {}
    overclaiming: dict[str, dict[str, Any]] = {}
    n_l2 = len(l2_matched_pairs)

    for q in ALL_CONTEXT_FIELDS:
        if n_l2 == 0:
            qualifier_accuracy[q] = None
            overclaiming[q] = {"count": 0, "gold_not_reported": 0, "rate_among_l2": 0.0, "rate_given_gold_nr": None}
            continue
        exact = sum(1 for g_m, p_m in l2_matched_pairs if getattr(g_m, q).lower() == getattr(p_m, q).lower())
        qualifier_accuracy[q] = round(exact / n_l2, 6)

        gold_nr = [1 for g_m, _ in l2_matched_pairs if getattr(g_m, q).lower() == "not_reported"]
        oc_count = sum(
            1
            for g_m, p_m in l2_matched_pairs
            if getattr(g_m, q).lower() == "not_reported"
            and getattr(p_m, q).lower() != "not_reported"
        )
        overclaiming[q] = {
            "count": oc_count,
            "gold_not_reported": len(gold_nr),
            "rate_among_l2": round(oc_count / n_l2, 6),
            "rate_given_gold_nr": round(oc_count / len(gold_nr), 6) if gold_nr else None,
        }

    # Context coverage (RQ1) across all gold and predicted assertions
    all_gold = [a for items in gold_by_pmid.values() for a in items]
    all_pred = [a for pmid in pmids for a in pred_by_pmid.get(pmid, [])]
    coverage_gold = {
        q: round(sum(1 for a in all_gold if getattr(a, q).lower() != "not_reported") / len(all_gold), 6)
        if all_gold
        else 0.0
        for q in ALL_CONTEXT_FIELDS
    }
    coverage_pred = {
        q: round(sum(1 for a in all_pred if getattr(a, q).lower() != "not_reported") / len(all_pred), 6)
        if all_pred
        else 0.0
        for q in ALL_CONTEXT_FIELDS
    }

    v_tot = schema_stats.get("verbatim_total", 0)
    v_true = schema_stats.get("verbatim_true", 0)
    n_valid = schema_stats.get("valid_assertions", 0)
    n_rej = schema_stats.get("rejected_assertions", 0)

    report = {
        "n_abstracts": len(pmids),
        "n_gold_assertions": len(all_gold),
        "n_pred_assertions": len(all_pred),
        "levels": level_results,
        "levels_level_change_in_only": _evaluate_level_change_in_only(
            pmids, gold_by_pmid, pred_by_pmid, levels, bootstrap_n=bootstrap_n, seed=seed
        ),
        "normalization": {
            "position_paired_count": pos_pairs,
            "position_pair_accuracy": round(norm_acc, 6),
            "gold_unmatched_names": gold_unmatched,
            "pred_unmatched_names": pred_unmatched,
            "l1_surface_fallback_matches": l1_surface_fallback,
            "l2_surface_fallback_matches": sum(
                1 for g_m, p_m in l2_matched_pairs if _matches_l1_info(g_m, p_m)[1]
            ),
        },
        "qualifier_accuracy_on_l2": qualifier_accuracy,
        "context_coverage_gold": coverage_gold,
        "context_coverage_pred": coverage_pred,
        "context_overclaiming_on_l2": overclaiming,
        "evidence_verbatim_rate": round(v_true / v_tot, 6) if v_tot > 0 else None,
        "schema_rejection_rate": round(n_rej / (n_valid + n_rej), 6) if (n_valid + n_rej) > 0 else None,
    }
    return report, error_rows, level_counts


def _resolve_split_pmids(db_path: str | Path, split: str) -> set[str]:
    p = Path(db_path)
    if not p.exists():
        raise SystemExit(f"Database not found for --split filter: {p}")
    con = sqlite3.connect(p)
    try:
        rows = con.execute("SELECT pmid FROM raw_abstracts WHERE split=?", (split,)).fetchall()
        return {str(r[0]) for r in rows}
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate extraction JSONL against gold_assertions.csv.")
    ap.add_argument("--gold", default="gold_assertions.csv")
    ap.add_argument("--pred", required=True, help="Extraction JSONL path")
    ap.add_argument("--aliases", default="data/aliases.yaml")
    ap.add_argument("--system", required=True, help="System name for output files (e.g. schema_gemini)")
    ap.add_argument("--split", choices=["dev", "test"], default=None)
    ap.add_argument("--db", default="corpus.db", help="SQLite DB used only if --split is provided")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--compare", default=None, help="Optional second JSONL for paired bootstrap F1 diff")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--no-ledger", action="store_true", help="Skip appending to evidence_ledger.csv")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    seed = int(cfg.get("seed", 42))
    bootstrap_n = int(cfg.get("bootstrap_n", 1000))

    index = load_aliases(args.aliases)
    allowed_pmids = _resolve_split_pmids(args.db, args.split) if args.split else None

    gold_by_pmid, gold_unmatched = load_gold_csv(args.gold, index, allowed_pmids=allowed_pmids)
    pred_by_pmid, pred_unmatched, schema_stats = load_predictions_jsonl(
        args.pred, index, split=args.split, allowed_pmids=allowed_pmids
    )

    report, error_rows, counts_a = evaluate_system(
        gold_by_pmid,
        pred_by_pmid,
        gold_unmatched,
        pred_unmatched,
        schema_stats,
        bootstrap_n=bootstrap_n,
        seed=seed,
    )
    report["system"] = args.system
    report["split"] = args.split or "all"

    if args.compare:
        comp_by_pmid, _, _ = load_predictions_jsonl(
            args.compare, index, split=args.split, allowed_pmids=allowed_pmids
        )
        pmids = sorted(gold_by_pmid.keys())
        counts_b_l2 = _per_abstract_counts(pmids, gold_by_pmid, comp_by_pmid, _matches_l2)
        report["paired_f1_diff_l2_vs_compare"] = paired_bootstrap_f1_diff(
            counts_a["L2"], counts_b_l2, bootstrap_n=bootstrap_n, seed=seed
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / f"extraction_{args.system}.json"
    err_out = out_dir / f"extraction_errors_{args.system}.csv"

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(err_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pmid", "error_type", "gold_row", "predicted_row"])
        writer.writeheader()
        writer.writerows(error_rows)

    if not args.no_ledger:
        cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
        ledger_path = cfg.get("paths", {}).get("ledger_csv", "results/evidence_ledger.csv")
        n_abs = report["n_abstracts"]
        for lvl in ("L1", "L2", "L3"):
            lvl_data = report["levels"][lvl]
            f1_ci = lvl_data["ci_95"]["f1"]
            append_ledger(
                claim_id=f"RQ3_{args.system}_{lvl}",
                metric=f"f1_{lvl.lower()}",
                value=lvl_data["f1"],
                ci_low=f1_ci[0],
                ci_high=f1_ci[1],
                n=n_abs,
                source_file=str(json_out),
                command=cmd_str,
                ledger_path=ledger_path,
            )

    print(
        f"Evaluated {args.system} on {report['n_abstracts']} abstracts: "
        f"L1 F1={report['levels']['L1']['f1']:.3f}, "
        f"L2 F1={report['levels']['L2']['f1']:.3f}, "
        f"L3 F1={report['levels']['L3']['f1']:.3f}"
    )


if __name__ == "__main__":
    main()
