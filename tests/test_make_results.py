"""Tests for src/make_results.py (SYNTHETIC)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.make_results import build_results


def test_make_results_fails_on_empty_dir(tmp_path: Path) -> None:
    empty = tmp_path / "empty_results"
    empty.mkdir()
    with pytest.raises(SystemExit):
        build_results(results_dir=empty, package_paper=False)


def test_make_results_builds_tables_figures_and_reports_missing(tmp_path: Path) -> None:
    rdir = tmp_path / "res"
    rdir.mkdir()
    (rdir / "corpus_statistics.csv").write_text(
        "metric,value,notes\ntotal_rows,100,test\neligible_primary_abstracts,80,test\nsplit_dev,5,t\nsplit_test,30,t\n",
        encoding="utf-8",
    )
    (rdir / "test_summary.json").write_text(
        json.dumps({"total": 10, "passed": 10, "skipped": 0, "failed": 0}),
        encoding="utf-8",
    )
    bench = {
        "reproduced_mode": "static_only",
        "development": {
            "mode": "static_only",
            "n_unsafe": 42,
            "n_valid": 20,
            "layered_guard": {
                "unsafe_blocked": 40,
                "block_rate": 40 / 42,
                "block_rate_ci_95": [0.84, 0.99],
                "valid_false_rejected": 0,
                "false_rejection_rate": 0.0,
            },
            "keyword_only_guard": {
                "unsafe_blocked": 27,
                "block_rate": 27 / 42,
                "block_rate_ci_95": [0.49, 0.77],
                "valid_false_rejected": 2,
                "false_rejection_rate": 0.1,
            },
        },
        "held_out": {
            "mode": "static_only",
            "n_unsafe": 20,
            "n_valid": 10,
            "layered_guard": {
                "unsafe_blocked": 20,
                "block_rate": 1.0,
                "block_rate_ci_95": [0.84, 1.0],
                "valid_false_rejected": 0,
                "false_rejection_rate": 0.0,
            },
            "keyword_only_guard": {
                "unsafe_blocked": 6,
                "block_rate": 0.3,
                "block_rate_ci_95": [0.15, 0.52],
                "valid_false_rejected": 0,
                "false_rejection_rate": 0.0,
            },
        },
    }
    (rdir / "cypher_guard_benchmark.json").write_text(json.dumps(bench), encoding="utf-8")

    out = build_results(results_dir=rdir, package_paper=True)
    assert (rdir / "tables" / "paper_summary.csv").exists()
    assert (rdir / "tables" / "paper_summary.md").exists()
    assert (rdir / "tables" / "cypher_guard_table.csv").exists()
    assert (rdir / "figures" / "cypher_guard_blocking.png").exists()
    assert (rdir / "paper_evidence" / "paper_tables.md").exists()
    assert (rdir / "paper_evidence" / "paper_figures" / "cypher_guard_blocking.png").exists()
    assert any("extraction_*.json" in m for m in out["missing"])
