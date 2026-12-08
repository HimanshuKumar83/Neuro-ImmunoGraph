"""Tests for src/evaluate_extraction.py using SYNTHETIC fixtures."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.evaluate_extraction import (
    bootstrap_prf_ci,
    evaluate_system,
    load_gold_csv,
    load_predictions_jsonl,
    paired_bootstrap_f1_diff,
)
from src.normalize import load_aliases

FIXTURE_GOLD = Path("tests/fixtures/synthetic_gold.csv")
FIXTURE_PREDS = Path("tests/fixtures/synthetic_preds.jsonl")
ALIASES_PATH = Path("data/aliases.yaml")


def test_evaluate_synthetic_levels_none_one_to_one_and_overclaiming() -> None:
    index = load_aliases(ALIASES_PATH)
    gold_by_pmid, gold_unmatched = load_gold_csv(FIXTURE_GOLD, index)
    pred_by_pmid, pred_unmatched, schema_stats = load_predictions_jsonl(FIXTURE_PREDS, index)

    # Gold has 1 unmatched ("UnknownProteinX"), Pred has 1 unmatched ("AnotherUnknownY")
    assert gold_unmatched == 1
    assert pred_unmatched == 1

    report, error_rows, _ = evaluate_system(
        gold_by_pmid,
        pred_by_pmid,
        gold_unmatched,
        pred_unmatched,
        schema_stats,
        bootstrap_n=200,
        seed=42,
    )

    # Abstracts: SYNTHETIC_1 (1 gold, 2 preds -> 1 TP, 1 FP at L1/L2; 0 TP at L3 because disease_subtype differs),
    # SYNTHETIC_2 (1 gold, 1 pred -> L1 TP, L2 FN+FP due to wrong polarity),
    # SYNTHETIC_3 (NONE gold, 1 pred -> 1 FP),
    # SYNTHETIC_4 (1 gold unmatched, 1 pred unmatched -> None!=None -> 1 FN, 1 FP)
    assert report["n_abstracts"] == 4
    assert report["levels"]["L1"]["tp"] == 2
    assert report["levels"]["L1"]["fp"] == 3
    assert report["levels"]["L1"]["fn"] == 1

    assert report["levels"]["L2"]["tp"] == 1
    assert report["levels"]["L2"]["fp"] == 4
    assert report["levels"]["L2"]["fn"] == 2

    # On SYNTHETIC_1, pred #1 has disease_subtype="RRMS" while gold="not_reported" -> L3 TP=0
    assert report["levels"]["L3"]["tp"] == 0
    assert report["context_overclaiming_on_l2"]["disease_subtype"]["count"] == 1
    assert report["context_overclaiming_on_l2"]["disease_subtype"]["rate_among_l2"] == 1.0
    assert report["evidence_verbatim_rate"] == 0.6  # 3 true out of 5 predictions
    assert report["schema_rejection_rate"] == pytest.approx(1 / 6, abs=1e-6)  # 1 error, 5 valid
    assert any(r["error_type"] == "qualifier_mismatch" for r in error_rows)
    assert "levels_level_change_in_only" in report
    assert report["levels_level_change_in_only"]["L2"]["tp"] == 1


def test_bootstrap_reproducibility() -> None:
    counts = [(1, 0, 0), (0, 1, 1), (1, 1, 0), (0, 0, 1), (1, 0, 1)]
    ci1 = bootstrap_prf_ci(counts, bootstrap_n=500, seed=42)
    ci2 = bootstrap_prf_ci(counts, bootstrap_n=500, seed=42)
    assert ci1 == ci2

    diff1 = paired_bootstrap_f1_diff(counts, [(0, 1, 1)] * 5, bootstrap_n=500, seed=42)
    diff2 = paired_bootstrap_f1_diff(counts, [(0, 1, 1)] * 5, bootstrap_n=500, seed=42)
    assert diff1 == diff2
    assert diff1["mean_diff"] > 0


def test_surface_fallback_for_both_unnormalized_names() -> None:
    from src.evaluate_extraction import NormalizedAssertion

    def _mk(pmid: str, subj: str, obj: str) -> NormalizedAssertion:
        return NormalizedAssertion(
            pmid=pmid,
            subject_raw=subj,
            object_raw=obj,
            subject_id="IL-17A",
            object_id=None,
            subject_type="Cytokine",
            object_type="Disease",
            predicate="LEVEL_CHANGE_IN",
            polarity="increased",
            comparator="healthy_controls",
            sample_matrix="plasma",
            assay_platform="ELISA",
            disease_phase="not_reported",
            disease_subtype="not_reported",
            evidence_sentence="SYNTHETIC",
        )

    gold = {"SYN_B1": [_mk("SYN_B1", "IL-17A", "Behçet's disease")]}
    pred_match = {"SYN_B1": [_mk("SYN_B1", "IL-17A", "Behcet disease")]}
    pred_nomatch = {"SYN_B1": [_mk("SYN_B1", "IL-17A", "Different disease")]}

    rep_ok, _, _ = evaluate_system(gold, pred_match, 1, 1, {}, bootstrap_n=50, seed=42)
    assert rep_ok["levels"]["L1"]["tp"] == 1
    assert rep_ok["levels"]["L2"]["tp"] == 1
    assert rep_ok["normalization"]["l1_surface_fallback_matches"] == 1
    assert rep_ok["normalization"]["l2_surface_fallback_matches"] == 1

    rep_no, _, _ = evaluate_system(gold, pred_nomatch, 1, 1, {}, bootstrap_n=50, seed=42)
    assert rep_no["levels"]["L1"]["tp"] == 0
    assert rep_no["normalization"]["l1_surface_fallback_matches"] == 0


def test_evaluate_cli_outputs_files(tmp_path: Path) -> None:
    out_dir = tmp_path / "res"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate_extraction",
            "--gold",
            str(FIXTURE_GOLD),
            "--pred",
            str(FIXTURE_PREDS),
            "--system",
            "SYNTHETIC_test",
            "--out-dir",
            str(out_dir),
            "--no-ledger",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Evaluated SYNTHETIC_test" in res.stdout
    json_file = out_dir / "extraction_SYNTHETIC_test.json"
    err_file = out_dir / "extraction_SYNTHETIC_test.csv"
    err_file = out_dir / "extraction_errors_SYNTHETIC_test.csv"
    assert json_file.exists()
    assert err_file.exists()
    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert data["system"] == "SYNTHETIC_test"
    with open(err_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
