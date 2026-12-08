"""Lenient parser mapping free-text LLM JSON outputs into Assertion schema fields (Section 6.3).

Every key variant and value-mapping rule is documented here so readers can
judge fairness against the schema-constrained extractor:

1. **JSON extraction from ``raw``**:
   - Strips optional Markdown code fences (`` ```json ... ``` ``).
   - Accepts either ``{"assertions": [...]}`` (or ``{"findings": [...]}`` /
     ``{"results": [...]}`` / ``{"relationships": [...]}``) or a top-level JSON list.
   - Unparseable JSON yields 0 assertions and increments ``unmappable_counts["json_parse_error"]``.

2. **Key normalization & accepted variants** (keys are lowercased with spaces/hyphens -> ``_``):
   - ``subject``: ``subject``, ``entity1``, ``entity_1``, ``cytokine``, ``analyte``, ``biomarker``, ``marker``, ``source``
   - ``subject_type``: ``subject_type``, ``entity1_type``, ``type1``, ``analyte_type``
   - ``object``: ``object``, ``entity2``, ``entity_2``, ``disease``, ``treatment``, ``cell_type``, ``target``, ``condition``, ``outcome``
   - ``object_type``: ``object_type``, ``entity2_type``, ``type2``, ``target_type``
   - ``predicate``: ``predicate``, ``relationship``, ``relation``, ``rel``, ``interaction``
   - ``polarity``: ``polarity``, ``direction``, ``change``, ``level_change``, ``trend``, ``effect``
   - ``comparator``: ``comparator``, ``compared_with``, ``control``, ``reference_group``, ``comparison``
   - ``sample_matrix``: ``sample_matrix``, ``sample_type``, ``matrix``, ``sample``, ``specimen``, ``biofluid``
   - ``assay_platform``: ``assay_platform``, ``assay``, ``platform``, ``method``, ``technique``
   - ``disease_phase``: ``disease_phase``, ``phase``, ``stage``, ``disease_stage``, ``clinical_phase``
   - ``disease_subtype``: ``disease_subtype``, ``subtype``, ``phenotype``, ``disease_phenotype``
   - ``evidence_sentence``: ``evidence_sentence``, ``evidence``, ``sentence``, ``supporting_sentence``, ``quote``, ``text``

3. **Value mapping rules** (case-insensitive substring/keyword matching):
   - ``predicate``:
     - contains ``secret`` / ``produc`` / ``releas`` / ``express`` + cell -> ``SECRETED_BY``
     - contains ``modulat`` / ``treat`` / ``therap`` / ``drug`` / ``reduc`` + treatment -> ``MODULATED_BY``
     - contains ``outcome`` / ``prognos`` / ``relapse`` / ``disability`` / ``edss`` / ``associat`` / ``correlat`` -> ``ASSOCIATED_WITH_OUTCOME``
     - contains ``level`` / ``chang`` / ``elevat`` / ``increas`` / ``decreas`` / ``differ`` -> ``LEVEL_CHANGE_IN``
     - unmappable: counted in ``unmappable_counts["predicate"]``, defaults to ``LEVEL_CHANGE_IN``.
   - ``polarity``:
     - ``no_change``: ``no significant difference``, ``no difference``, ``unchanged``, ``no change``, ``similar``, ``comparable``, ``not significant``
     - ``increased``: ``up``, ``higher``, ``elevated``, ``increased``, ``increase``, ``upregulated``, ``up-regulated``, ``raised``, ``greater``
     - ``decreased``: ``down``, ``lower``, ``reduced``, ``decreased``, ``decrease``, ``downregulated``, ``down-regulated``, ``diminished``
     - ``positive``: ``positive``, ``positively``, ``worse``, ``risk``
     - ``negative``: ``negative``, ``negatively``, ``protective``
     - ``none``: ``none``, ``neutral``, ``not applicable``, ``n/a``
     - unmappable: counted in ``unmappable_counts["polarity"]``, defaults to ``no_change`` (or ``none`` for ``SECRETED_BY`` / ``ASSOCIATED_WITH_OUTCOME``).
   - ``comparator``:
     - ``healthy_controls``: ``healthy``, ``hc``, ``normal control``, ``control subject``
     - ``other_disease_controls``: ``other disease``, ``non-inflammatory``, ``ond``, ``other neurological``
     - ``disease_phase_comparison``: ``remission``, ``relapse vs``, ``phase``
     - ``pre_vs_post_treatment``: ``pre``, ``post``, ``baseline``, ``before``, ``after``
     - missing/``not reported``/``unknown``/``na`` -> ``not_reported``; other non-empty -> ``other`` (counted).
   - ``sample_matrix``:
     - ``CSF``: ``csf``, ``cerebrospinal fluid``, ``spinal fluid``
     - ``serum``: ``serum``, ``sera``
     - ``plasma``: ``plasma``
     - missing/``not reported`` -> ``not_reported``; other non-empty -> ``other`` (counted).
   - ``assay_platform``:
     - ``ELISA``: ``elisa``, ``enzyme-linked``
     - ``multiplex``: ``multiplex``, ``luminex``, ``meso scale``, ``msd``, ``cytometric bead``
     - ``SIMOA``: ``simoa``, ``single molecule array``
     - missing/``not reported`` -> ``not_reported``; other non-empty -> ``other`` (counted).
   - ``disease_phase``:
     - ``relapse``: ``relaps``, ``exacerbat``, ``attack``
     - ``remission``: ``remiss``
     - ``acute``: ``acute``
     - ``progressive``: ``progressiv``
     - ``stable``: ``stable``
     - missing/``not reported`` -> ``not_reported``; other non-empty -> ``not_reported`` (counted).
   - ``disease_subtype``: kept as short text if non-empty and not ``not reported``/``none``/``na``/``unknown``, else ``not_reported``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "subject": ("subject", "entity1", "entity_1", "cytokine", "analyte", "biomarker", "marker", "source"),
    "subject_type": ("subject_type", "entity1_type", "type1", "analyte_type"),
    "object": ("object", "entity2", "entity_2", "disease", "treatment", "cell_type", "target", "condition", "outcome"),
    "object_type": ("object_type", "entity2_type", "type2", "target_type"),
    "predicate": ("predicate", "relationship", "relation", "rel", "interaction"),
    "polarity": ("polarity", "direction", "change", "level_change", "trend", "effect"),
    "comparator": ("comparator", "compared_with", "control", "reference_group", "comparison"),
    "sample_matrix": ("sample_matrix", "sample_type", "matrix", "sample", "specimen", "biofluid"),
    "assay_platform": ("assay_platform", "assay", "platform", "method", "technique"),
    "disease_phase": ("disease_phase", "phase", "stage", "disease_stage", "clinical_phase"),
    "disease_subtype": ("disease_subtype", "subtype", "phenotype", "disease_phenotype"),
    "evidence_sentence": ("evidence_sentence", "evidence", "sentence", "supporting_sentence", "quote", "text"),
}

_EMPTY_TOKENS = {"", "none", "null", "na", "n/a", "not reported", "not_reported", "unknown", "unspecified", "not stated"}


def _norm_key(k: str) -> str:
    return re.sub(r"[\s\-]+", "_", k.strip().lower())


def _extract_field(item: dict[str, Any], field: str) -> str:
    norm_map = {_norm_key(str(k)): v for k, v in item.items()}
    for alias in KEY_ALIASES[field]:
        if alias in norm_map and norm_map[alias] is not None:
            val = str(norm_map[alias]).strip()
            if val:
                return val
    return ""


def _is_empty_val(val: str) -> bool:
    return val.strip().lower() in _EMPTY_TOKENS


def _map_predicate(raw_pred: str, counts: Counter[str]) -> str:
    s = raw_pred.strip().lower()
    if not s:
        counts["predicate"] += 1
        return "LEVEL_CHANGE_IN"
    if any(k in s for k in ("secret", "produc", "releas", "express")):
        return "SECRETED_BY"
    if any(k in s for k in ("modulat", "treat", "therap", "drug", "respon")):
        return "MODULATED_BY"
    if any(k in s for k in ("outcome", "prognos", "disabil", "edss", "associat", "correlat")):
        return "ASSOCIATED_WITH_OUTCOME"
    if any(k in s for k in ("level", "chang", "elevat", "increas", "decreas", "differ", "up", "down")):
        return "LEVEL_CHANGE_IN"
    counts["predicate"] += 1
    return "LEVEL_CHANGE_IN"


def _map_polarity(raw_pol: str, predicate: str, counts: Counter[str]) -> str:
    s = raw_pol.strip().lower()
    if any(k in s for k in ("no significant difference", "no_change", "no change", "no difference", "unchanged", "similar", "comparable", "not significant")):
        return "no_change"
    if any(k in s for k in ("increased", "increase", "elevated", "higher", "upregulated", "up-regulated", "raised", "greater", "up")):
        return "increased"
    if any(k in s for k in ("decreased", "decrease", "lower", "reduced", "downregulated", "down-regulated", "diminished", "down")):
        return "decreased"
    if any(k in s for k in ("positive", "positively", "worse", "risk")):
        return "positive"
    if any(k in s for k in ("negative", "negatively", "protective")):
        return "negative"
    if s in ("none", "neutral", "n/a", "not applicable"):
        return "none"

    counts["polarity"] += 1
    if predicate in ("SECRETED_BY", "ASSOCIATED_WITH_OUTCOME"):
        return "none"
    return "no_change"


def _map_comparator(raw_val: str, counts: Counter[str]) -> str:
    if _is_empty_val(raw_val):
        return "not_reported"
    s = raw_val.strip().lower()
    if any(k in s for k in ("healthy", "hc", "normal control", "control subject")):
        return "healthy_controls"
    if any(k in s for k in ("other disease", "non-inflammatory", "ond", "other neurological")):
        return "other_disease_controls"
    if any(k in s for k in ("remission", "relapse vs", "phase")):
        return "disease_phase_comparison"
    if any(k in s for k in ("pre", "post", "baseline", "before", "after")):
        return "pre_vs_post_treatment"
    counts["comparator"] += 1
    return "other"


def _map_sample_matrix(raw_val: str, counts: Counter[str]) -> str:
    if _is_empty_val(raw_val):
        return "not_reported"
    s = raw_val.strip().lower()
    if any(k in s for k in ("csf", "cerebrospinal fluid", "spinal fluid")):
        return "CSF"
    if "serum" in s or "sera" in s:
        return "serum"
    if "plasma" in s:
        return "plasma"
    counts["sample_matrix"] += 1
    return "other"


def _map_assay_platform(raw_val: str, counts: Counter[str]) -> str:
    if _is_empty_val(raw_val):
        return "not_reported"
    s = raw_val.strip().lower()
    if "elisa" in s or "enzyme-linked" in s:
        return "ELISA"
    if any(k in s for k in ("multiplex", "luminex", "meso scale", "msd", "cytometric bead")):
        return "multiplex"
    if "simoa" in s or "single molecule array" in s:
        return "SIMOA"
    counts["assay_platform"] += 1
    return "other"


def _map_disease_phase(raw_val: str, counts: Counter[str]) -> str:
    if _is_empty_val(raw_val):
        return "not_reported"
    s = raw_val.strip().lower()
    if any(k in s for k in ("relaps", "exacerbat", "attack")):
        return "relapse"
    if "remiss" in s:
        return "remission"
    if "acute" in s:
        return "acute"
    if "progressiv" in s:
        return "progressive"
    if "stable" in s:
        return "stable"
    counts["disease_phase"] += 1
    return "not_reported"


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_freetext_raw(raw: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse a raw freetext JSON string into normalized assertion dicts + unmappable counts."""
    counts: Counter[str] = Counter()
    cleaned = _strip_code_fences(raw or "")
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        counts["json_parse_error"] += 1
        return [], dict(counts)

    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        items = None
        for key in ("assertions", "findings", "results", "relationships"):
            if isinstance(parsed.get(key), list):
                items = parsed[key]
                break
        if items is None:
            counts["json_parse_error"] += 1
            return [], dict(counts)
    else:
        counts["json_parse_error"] += 1
        return [], dict(counts)

    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            counts["non_dict_item"] += 1
            continue

        subj = _extract_field(item, "subject")
        obj = _extract_field(item, "object")
        pred = _map_predicate(_extract_field(item, "predicate"), counts)
        pol = _map_polarity(_extract_field(item, "polarity"), pred, counts)
        subj_type = _extract_field(item, "subject_type") or "Biomarker"
        obj_type = _extract_field(item, "object_type") or (
            "CellType" if pred == "SECRETED_BY" else ("Treatment" if pred == "MODULATED_BY" else "Disease")
        )
        subtype_raw = _extract_field(item, "disease_subtype")
        subtype = "not_reported" if _is_empty_val(subtype_raw) else subtype_raw

        out.append(
            {
                "subject": subj,
                "subject_type": subj_type,
                "predicate": pred,
                "object": obj,
                "object_type": obj_type,
                "polarity": pol,
                "comparator": _map_comparator(_extract_field(item, "comparator"), counts),
                "sample_matrix": _map_sample_matrix(_extract_field(item, "sample_matrix"), counts),
                "assay_platform": _map_assay_platform(_extract_field(item, "assay_platform"), counts),
                "disease_phase": _map_disease_phase(_extract_field(item, "disease_phase"), counts),
                "disease_subtype": subtype,
                "evidence_sentence": _extract_field(item, "evidence_sentence"),
            }
        )
    return out, dict(counts)


def parse_freetext_jsonl(in_path: str | Path, out_path: str | Path) -> dict[str, int]:
    """Read raw freetext JSONL, map assertions, write parsed JSONL, return aggregate unmappable counts."""
    p_in = Path(in_path)
    if not p_in.exists() or p_in.stat().st_size == 0:
        raise SystemExit(f"Input freetext JSONL missing or empty: {p_in}")

    p_out = Path(out_path)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    agg_counts: Counter[str] = Counter()

    with open(p_in, "r", encoding="utf-8") as fin, open(p_out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            assertions, u_counts = parse_freetext_raw(rec.get("raw", ""))
            agg_counts.update(u_counts)
            rec["assertions"] = assertions
            rec["unmappable_counts"] = u_counts
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return dict(agg_counts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse free-text extraction JSONL into Assertion fields.")
    ap.add_argument("--in", dest="in_path", required=True, help="Raw freetext JSONL from extract.py --mode freetext")
    ap.add_argument("--out", required=True, help="Output parsed JSONL path")
    args = ap.parse_args()

    counts = parse_freetext_jsonl(args.in_path, args.out)
    print(f"Wrote {args.out}. Unmappable counts: {counts}")


if __name__ == "__main__":
    main()
