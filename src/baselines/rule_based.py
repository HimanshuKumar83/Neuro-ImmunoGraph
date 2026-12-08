"""Dictionary + regex rule-based extraction baseline (Section 6.3).

Developed on synthetic fixtures and the ``dev`` split only.

Extraction rules and regex patterns:
1. **Sentence splitting**: splits abstract text on sentence boundaries
   ``(?<=[.!?])\\s+``.
2. **Entity co-occurrence**: for each sentence containing at least one analyte
   alias (``Cytokine`` or ``Biomarker`` from ``data/aliases.yaml``) and at least
   one disease alias (``Disease``), emit a ``LEVEL_CHANGE_IN`` assertion for each
   ``(analyte, disease)`` pair in that sentence (deduplicated per sentence).
   Matching uses word boundaries over ``canonicalize_surface`` tokens.
3. **Polarity cues** (if no polarity cue matches, **do not emit an assertion** for that sentence):
   - ``no_change``: ``\\b(no significant difference|no difference|unchanged|did not differ|not significantly different)\\b``
   - ``increased``: ``\\b(elevated|increased|increase|higher|upregulated|up-regulated|raised)\\b``
   - ``decreased``: ``\\b(decreased|decrease|lower|reduced|downregulated|down-regulated|diminished)\\b``
4. **Qualifier regexes** (checked on the sentence; ``not_reported`` if absent):
   - ``sample_matrix``: ``CSF`` (``\\b(csf|cerebrospinal fluid)\\b``), ``serum`` (``\\bserum\\b``), ``plasma`` (``\\bplasma\\b``)
   - ``assay_platform``: ``ELISA`` (``\\belisa\\b``), ``SIMOA`` (``\\bsimoa\\b``), ``multiplex`` (``\\b(luminex|multiplex)\\b``)
   - ``disease_phase``: ``relapse`` (``\\brelaps(e|ing)?\\b``), ``remission`` (``\\bremission\\b``), ``acute`` (``\\bacute\\b``), ``progressive`` (``\\bprogressive\\b``), ``stable`` (``\\bstable\\b``)
   - ``comparator``: ``healthy_controls`` (``\\b(healthy controls?|healthy subjects?|hc)\\b``), ``other_disease_controls`` (``\\b(other neurological diseases?|ond|disease controls?)\\b``)
   - ``disease_subtype``: ``\\b(RRMS|SPMS|PPMS|AQP4\\+|AQP4-positive|MOG\\+)\\b``
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from src.normalize import AliasIndex, canonicalize_surface, load_aliases

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_POLARITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("no_change", re.compile(r"\b(no significant difference|no difference|unchanged|did not differ|not significantly different)\b", re.I)),
    ("increased", re.compile(r"\b(elevated|increased|increase|higher|upregulated|up-regulated|raised)\b", re.I)),
    ("decreased", re.compile(r"\b(decreased|decrease|lower|reduced|downregulated|down-regulated|diminished)\b", re.I)),
)

_MATRIX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CSF", re.compile(r"\b(csf|cerebrospinal fluid)\b", re.I)),
    ("serum", re.compile(r"\bserum\b", re.I)),
    ("plasma", re.compile(r"\bplasma\b", re.I)),
)

_ASSAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ELISA", re.compile(r"\belisa\b", re.I)),
    ("SIMOA", re.compile(r"\bsimoa\b", re.I)),
    ("multiplex", re.compile(r"\b(luminex|multiplex)\b", re.I)),
)

_PHASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("relapse", re.compile(r"\brelaps(e|ing)?\b", re.I)),
    ("remission", re.compile(r"\bremission\b", re.I)),
    ("acute", re.compile(r"\bacute\b", re.I)),
    ("progressive", re.compile(r"\bprogressive\b", re.I)),
    ("stable", re.compile(r"\bstable\b", re.I)),
)

_COMPARATOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("healthy_controls", re.compile(r"\b(healthy controls?|healthy subjects?|hc)\b", re.I)),
    ("other_disease_controls", re.compile(r"\b(other neurological diseases?|ond|disease controls?)\b", re.I)),
)

_SUBTYPE_RE = re.compile(r"\b(RRMS|SPMS|PPMS|AQP4\+|AQP4-positive|MOG\+)\b")


def _first_match(patterns: tuple[tuple[str, re.Pattern[str]], ...], text: str, default: Optional[str]) -> Optional[str]:
    for label, pat in patterns:
        if pat.search(text):
            return label
    return default


def _build_alias_patterns(index: AliasIndex, target_types: set[str]) -> list[tuple[str, str, re.Pattern[str]]]:
    """Return ``[(canonical_id, entity_type, compiled_regex), ...]`` for ``target_types``."""
    out: list[tuple[str, str, re.Pattern[str]]] = []
    for cid, entry in index.entries.items():
        if entry.entity_type not in target_types:
            continue
        surfaces = {canonicalize_surface(s) for s in (cid, entry.preferred_name, *entry.aliases)}
        surfaces.discard("")
        # Sort longest-first so multi-word aliases match before short abbreviations
        alts = sorted((re.escape(s) for s in surfaces), key=len, reverse=True)
        pat = re.compile(r"\b(?:" + "|".join(alts) + r")\b")
        out.append((cid, entry.entity_type, pat))
    return out


def extract_rule_based(abstract_text: str, index: AliasIndex) -> list[dict[str, Any]]:
    """Extract ``LEVEL_CHANGE_IN`` assertions from ``abstract_text`` using dictionary + regex rules."""
    analyte_pats = _build_alias_patterns(index, {"Cytokine", "Biomarker"})
    disease_pats = _build_alias_patterns(index, {"Disease"})

    assertions: list[dict[str, Any]] = []
    for sent in _SENT_SPLIT_RE.split(abstract_text.strip()):
        sent = sent.strip()
        if not sent:
            continue
        sent_canon = canonicalize_surface(sent)
        found_analytes = [(cid, etype) for cid, etype, pat in analyte_pats if pat.search(sent_canon)]
        found_diseases = [cid for cid, _, pat in disease_pats if pat.search(sent_canon)]
        if not found_analytes or not found_diseases:
            continue

        polarity = _first_match(_POLARITY_PATTERNS, sent, None)
        if polarity is None:
            continue
        matrix = _first_match(_MATRIX_PATTERNS, sent, "not_reported")
        assay = _first_match(_ASSAY_PATTERNS, sent, "not_reported")
        phase = _first_match(_PHASE_PATTERNS, sent, "not_reported")
        comparator = _first_match(_COMPARATOR_PATTERNS, sent, "not_reported")
        sub_m = _SUBTYPE_RE.search(sent)
        subtype = sub_m.group(1) if sub_m else "not_reported"

        seen_pairs: set[tuple[str, str]] = set()
        for subj_id, subj_type in found_analytes:
            for obj_id in found_diseases:
                if (subj_id, obj_id) in seen_pairs:
                    continue
                seen_pairs.add((subj_id, obj_id))
                assertions.append(
                    {
                        "subject": subj_id,
                        "subject_type": subj_type,
                        "predicate": "LEVEL_CHANGE_IN",
                        "object": obj_id,
                        "object_type": "Disease",
                        "polarity": polarity,
                        "comparator": comparator,
                        "sample_matrix": matrix,
                        "assay_platform": assay,
                        "disease_phase": phase,
                        "disease_subtype": subtype,
                        "evidence_sentence": sent,
                        "evidence_verbatim": True,
                    }
                )
    return assertions


def run_on_records(
    records: list[tuple[str, str, str]],
    split: str,
    index: AliasIndex,
    out_path: str | Path,
) -> Path:
    """Run rule-based extraction on ``[(pmid, title, abstract_text), ...]`` and write JSONL."""
    p_out = Path(out_path)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with open(p_out, "w", encoding="utf-8") as f:
        for pmid, _title, abstract in records:
            assertions = extract_rule_based(abstract, index)
            rec = {
                "pmid": pmid,
                "mode": "rule_based",
                "provider": "local",
                "model": "rule_based_v0.1",
                "split": split,
                "time": now,
                "raw": "",
                "assertions": assertions,
                "errors": [],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return p_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Rule-based extraction baseline.")
    ap.add_argument("--db", default="corpus.db")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--aliases", default="data/aliases.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--input-jsonl", default=None, help="Optional JSONL of {pmid, title, abstract_text} for fixtures")
    args = ap.parse_args()

    if args.split == "test":
        gold = "gold_assertions.csv"
        if not args.allow_test or not os.path.exists(gold) or sum(1 for _ in open(gold, encoding="utf-8")) < 2:
            raise SystemExit(
                "Refusing to run on TEST: finish gold_assertions.csv first, then pass --allow-test."
            )

    index = load_aliases(args.aliases)
    if args.input_jsonl:
        records = []
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    records.append((str(d["pmid"]), str(d.get("title", "")), str(d["abstract_text"])))
    else:
        if not Path(args.db).exists():
            raise SystemExit(f"Database not found: {args.db}")
        con = sqlite3.connect(args.db)
        try:
            records = con.execute(
                "SELECT pmid, title, abstract_text FROM raw_abstracts WHERE split=? ORDER BY pmid",
                (args.split,),
            ).fetchall()
        finally:
            con.close()

    if not records:
        raise SystemExit(f"No abstracts found for split={args.split}.")

    out = args.out or f"runs/extractions_{args.split}_rule_based_local.jsonl"
    run_on_records(records, args.split, index, out)
    print(f"Saved rule-based extractions for {len(records)} abstracts to {out}")


if __name__ == "__main__":
    main()
