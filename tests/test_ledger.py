"""Tests for src/ledger.py (SYNTHETIC fixtures only)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.ledger import LEDGER_COLUMNS, append_ledger, capture_environment, load_config


def test_append_ledger_creates_and_appends(tmp_path: Path) -> None:
    ledger_file = tmp_path / "evidence_ledger.csv"
    append_ledger(
        claim_id="SYNTHETIC_C1",
        metric="f1_l2",
        value=0.75,
        ci_low=0.60,
        ci_high=0.90,
        n=5,
        source_file="tests/fixtures/synthetic.json",
        command="pytest",
        ledger_path=ledger_file,
        git_commit="abc1234",
        timestamp="2026-12-08T00:00:00+00:00",
    )
    append_ledger(
        claim_id="SYNTHETIC_C2",
        metric="precision_l1",
        value=0.80,
        source_file="tests/fixtures/synthetic.json",
        command="pytest",
        ledger_path=ledger_file,
        git_commit="abc1234",
        timestamp="2026-12-08T00:01:00+00:00",
    )

    with open(ledger_file, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert list(rows[0].keys()) == LEDGER_COLUMNS
    assert rows[0]["claim_id"] == "SYNTHETIC_C1"
    assert rows[0]["value"] == "0.75"
    assert rows[1]["ci_low"] == ""


def test_capture_environment_writes_expected_keys(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("seed: 42\nllm:\n  provider: gemini\n  model: gemini-2.5-flash\n", encoding="utf-8")
    out = tmp_path / "environment.json"

    info = capture_environment(out_path=out, config_path=cfg)
    loaded = json.loads(out.read_text(encoding="utf-8"))

    assert loaded["seed"] == 42
    assert loaded["provider"] == "gemini"
    assert loaded["model_id"] == "gemini-2.5-flash"
    assert "python_version" in loaded
    assert "packages" in loaded
    assert info["ram_gb"] > 0


def test_load_config_reads_repo_config() -> None:
    cfg = load_config("config.yaml")
    assert cfg["seed"] == 42
    assert cfg["bootstrap_n"] == 1000
