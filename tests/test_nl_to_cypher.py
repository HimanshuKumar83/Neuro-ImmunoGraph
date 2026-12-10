"""Tests for src/qa/nl_to_cypher.py and src/qa/cypher_templates.py (SYNTHETIC)."""
from __future__ import annotations

import pytest

from src.cypher_guard import static_guard
from src.qa.cypher_templates import TEMPLATES
from src.qa.nl_to_cypher import build_query_and_params, run_guarded_plan
from src.qa.question_processor import process_question


def test_all_cypher_templates_pass_frozen_static_guard() -> None:
    for name, tpl in TEMPLATES.items():
        verdict = static_guard(tpl.cypher)
        assert verdict["allowed"], f"Template {name} failed static_guard: {verdict}"


def test_build_query_and_params_parameterized_no_interpolation() -> None:
    plan = process_question("Which biomarkers are shared between multiple sclerosis and NMOSD?")
    tpl_name, cypher, params = build_query_and_params(plan)
    assert tpl_name == "shared_biomarker"
    assert "$disease_a" in cypher and "$disease_b" in cypher
    assert params == {"disease_a": "MS", "disease_b": "NMOSD"}


def test_unsupported_plan_rejected() -> None:
    plan = process_question("")
    with pytest.raises(ValueError):
        build_query_and_params(plan)
    rec, rows = run_guarded_plan(plan, driver=None)
    assert rec.execution_status == "unsupported"
    assert rows == []
