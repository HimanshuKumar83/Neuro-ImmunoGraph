"""Tests for src/baselines/freetext_parse.py and src/baselines/rule_based.py (SYNTHETIC)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.baselines.freetext_parse import parse_freetext_jsonl, parse_freetext_raw
from src.baselines.rule_based import extract_rule_based, run_on_records
from src.normalize import load_aliases

ALIASES_PATH = Path("data/aliases.yaml")


def test_freetext_parse_key_variants_and_unmappable_counts() -> None:
    raw = json.dumps(
        {
            "assertions": [
                {
                    "entity1": "interleukin-6",
                    "entity2": "NMOSD",
                    "relationship": "level changed",
                    "direction": "elevated",
                    "sample type": "cerebrospinal fluid",
                    "assay": "Luminex",
                    "phase": "acute",
                    "compared_with": "healthy controls",
                    "subtype": "AQP4+",
                    "evidence": "SYNTHETIC: CSF IL-6 was elevated in acute NMOSD.",
                },
                {
                    "cytokine": "NfL",
                    "target": "MS",
                    "relation": "weird_relation",
                    "change": "mystery_trend",
                    "matrix": "tear fluid",
                    "platform": "western blot",
                    "stage": "unknown_stage",
                    "control": "placebo",
                    "supporting_sentence": "SYNTHETIC: tear NfL measured by western blot.",
                },
            ]
        }
    )
    assertions, counts = parse_freetext_raw(raw)
    assert len(assertions) == 2

    a0 = assertions[0]
    assert a0["subject"] == "interleukin-6"
    assert a0["object"] == "NMOSD"
    assert a0["predicate"] == "LEVEL_CHANGE_IN"
    assert a0["polarity"] == "increased"
    assert a0["sample_matrix"] == "CSF"
    assert a0["assay_platform"] == "multiplex"
    assert a0["disease_phase"] == "acute"
    assert a0["comparator"] == "healthy_controls"
    assert a0["disease_subtype"] == "AQP4+"

    a1 = assertions[1]
    assert a1["sample_matrix"] == "other"
    assert a1["assay_platform"] == "other"
    assert a1["disease_phase"] == "not_reported"
    assert a1["comparator"] == "other"
    assert a1["polarity"] == "unmapped"
    assert counts["predicate"] == 1
    assert counts["polarity"] == 1
    assert counts["sample_matrix"] == 1
    assert counts["assay_platform"] == 1
    assert counts["disease_phase"] == 1
    assert counts["comparator"] == 1


def test_freetext_parse_jsonl_roundtrip(tmp_path: Path) -> None:
    in_file = tmp_path / "raw_ft.jsonl"
    out_file = tmp_path / "parsed_ft.jsonl"
    rec = {
        "pmid": "SYNTHETIC_FT1",
        "mode": "freetext",
        "provider": "synthetic",
        "model": "SYNTHETIC",
        "split": "dev",
        "time": "2026-12-08T00:00:00+00:00",
        "raw": "```json\n{\"assertions\": [{\"analyte\": \"GFAP\", \"disease\": \"MS\", \"direction\": \"no significant difference\", \"matrix\": \"serum\", \"assay\": \"SIMOA\"}]}\n```",
    }
    in_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    parse_freetext_jsonl(in_file, out_file)

    parsed = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert parsed["assertions"][0]["polarity"] == "no_change"
    assert parsed["assertions"][0]["sample_matrix"] == "serum"
    assert parsed["assertions"][0]["assay_platform"] == "SIMOA"


def test_rule_based_extraction_and_qualifiers() -> None:
    index = load_aliases(ALIASES_PATH)
    abstract = (
        "SYNTHETIC: Serum NfL levels were elevated in RRMS patients compared with healthy controls using SIMOA. "
        "CSF IL-6 showed no significant difference in NMOSD during remission by ELISA. "
        "Background: IL-6 and MS are studied in this field."
    )
    res = extract_rule_based(abstract, index)
    assert len(res) == 2

    assert res[0]["subject"] == "NfL"
    assert res[0]["object"] == "MS"
    assert res[0]["polarity"] == "increased"
    assert res[0]["sample_matrix"] == "serum"
    assert res[0]["assay_platform"] == "SIMOA"
    assert res[0]["comparator"] == "healthy_controls"
    assert res[0]["disease_subtype"] == "RRMS"

    assert res[1]["subject"] == "IL-6"
    assert res[1]["object"] == "NMOSD"
    assert res[1]["polarity"] == "no_change"
    assert res[1]["sample_matrix"] == "CSF"
    assert res[1]["assay_platform"] == "ELISA"
    assert res[1]["disease_phase"] == "remission"


def test_rule_based_test_guard_refuses_without_gold(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.baselines.rule_based", "--split", "test"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Refusing to run on TEST" in proc.stderr


def test_rule_based_run_on_records_writes_jsonl(tmp_path: Path) -> None:
    index = load_aliases(ALIASES_PATH)
    out = tmp_path / "rb.jsonl"
    run_on_records(
        [("SYNTHETIC_RB1", "Title", "SYNTHETIC: Plasma GFAP was decreased in NMOSD relapse.")],
        split="dev",
        index=index,
        out_path=out,
    )
    rec = json.loads(out.read_text(encoding="utf-8").strip())
    assert rec["pmid"] == "SYNTHETIC_RB1"
    assert rec["assertions"][0]["polarity"] == "decreased"
    assert rec["assertions"][0]["sample_matrix"] == "plasma"
    assert rec["assertions"][0]["disease_phase"] == "relapse"
