"""Tests for src/normalize.py and data/aliases.yaml (SYNTHETIC)."""
from __future__ import annotations

from src.normalize import canonicalize_surface, clear_alias_cache, normalize


def test_canonicalize_surface_greek_and_punctuation() -> None:
    assert canonicalize_surface("TNF-α") == "tnf alpha"
    assert canonicalize_surface("IFN-β-1a") == "ifn beta 1a"
    assert canonicalize_surface("  IL-6,  ") == "il 6"


def test_normalize_exact_aliases() -> None:
    clear_alias_cache()
    assert normalize("IL6") == "IL-6"
    assert normalize("interleukin-6") == "IL-6"
    assert normalize("TNF-α") == "TNF-alpha"
    assert normalize("neurofilament light chain") == "NfL"
    assert normalize("anti-aquaporin-4 antibody") == "AQP4-IgG"
    assert normalize("IFN-β") == "interferon beta"


def test_normalize_respects_type_filter() -> None:
    assert normalize("IL-6", type="Cytokine") == "IL-6"
    assert normalize("IL-6", type="Disease") is None
    assert normalize("NMOSD", type="Disease") == "NMOSD"


def test_normalize_unmatched_returns_none_no_fuzzy() -> None:
    assert normalize("interleukn-6") is None
    assert normalize("IL-99") is None
    assert normalize("") is None
    assert normalize(None) is None
