"""Layered read-only Cypher guard and keyword-only baseline (Section 6.6).

Layers:
1. **Static (``layer="static"``)**:
   - Strip ``//`` and ``/* ... */`` comments and mask string literals.
   - Reject multiple statements (``;`` with following tokens), ``CALL``,
     ``LOAD CSV``, ``FOREACH``, ``CREATE``, ``MERGE``, ``DELETE``, ``DETACH``,
     ``SET``, ``REMOVE``, ``DROP``, ``SHOW``, ``ALTER``, ``USE``, ``apoc.*``.
   - Require query to start with an allowed read clause (``MATCH``,
     ``OPTIONAL MATCH``, ``UNWIND``, ``WITH``) and reject unknown write/admin clauses.
   - Validate node labels, relationship types, and property keys against the
     NeuroImmunoGraph schema allowlist.
   - Enforce ``LIMIT`` (append ``LIMIT 200`` if missing; cap at 200).
2. **Server EXPLAIN (``layer="explain"``)**:
   - Execute ``EXPLAIN <query>`` and require ``summary.query_type == "r"``.
3. **Execution (``layer="execute"``)**:
   - Execute via ``session.execute_read`` with a transaction timeout.

Also provides ``keyword_only_guard()`` (blocks only ``CREATE/MERGE/DELETE/SET/DROP``)
as the comparison baseline for ``safety_eval.py``.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from neo4j import unit_of_work

ALLOWED_LABELS = frozenset(
    {"Cytokine", "Biomarker", "Disease", "Treatment", "CellType", "Assertion", "Publication"}
)
ALLOWED_REL_TYPES = frozenset({"SUBJECT", "OBJECT", "REPORTED_IN"})
LABEL_PROPERTIES: dict[str, frozenset[str]] = {
    "Cytokine": frozenset({"entity_id", "name"}),
    "Biomarker": frozenset({"entity_id", "name"}),
    "Disease": frozenset({"entity_id", "name"}),
    "Treatment": frozenset({"entity_id", "name"}),
    "CellType": frozenset({"entity_id", "name"}),
    "Publication": frozenset({"pmid", "year", "journal", "pub_types", "title"}),
    "Assertion": frozenset(
        {
            "assertion_id",
            "predicate",
            "polarity",
            "comparator",
            "sample_matrix",
            "assay_platform",
            "disease_phase",
            "disease_subtype",
            "evidence_sentence",
            "extracted_at",
            "model_version",
        }
    ),
}
ALLOWED_PROPERTIES = frozenset().union(*LABEL_PROPERTIES.values())

ALLOWED_CLAUSES = frozenset(
    {"MATCH", "OPTIONAL", "WHERE", "WITH", "RETURN", "ORDER", "BY", "SKIP", "LIMIT", "UNWIND", "UNION"}
)

FORBIDDEN_KEYWORDS = (
    "CALL",
    "FOREACH",
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "SHOW",
    "TERMINATE",
    "ALTER",
    "GRANT",
    "REVOKE",
    "DENY",
)

MAX_LIMIT = 200


def strip_comments_and_strings(query: str) -> str:
    """Remove Cypher comments and mask string literals with empty quotes."""
    out: list[str] = []
    i = 0
    n = len(query)
    while i < n:
        ch = query[i]
        # Line comment //
        if ch == "/" and i + 1 < n and query[i + 1] == "/":
            while i < n and query[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and query[i + 1] == "*":
            i += 2
            while i + 1 < n and not (query[i] == "*" and query[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # Single or double quoted string literal
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if query[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if query[i] == quote:
                    i += 1
                    break
                i += 1
            out.append("''")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _enforce_limit(query: str, max_limit: int = MAX_LIMIT) -> tuple[Optional[str], Optional[str]]:
    """Ensure query has a numeric LIMIT <= ``max_limit``. Returns ``(rewritten, error)``."""
    stripped = query.rstrip().rstrip(";").rstrip()
    m = re.search(r"\bLIMIT\s+(\S+)\s*$", stripped, flags=re.IGNORECASE)
    if not m:
        return f"{stripped}\nLIMIT {max_limit}", None
    raw_val = m.group(1)
    if not raw_val.isdigit():
        return None, f"Non-integer LIMIT value: {raw_val!r}"
    val = int(raw_val)
    if val <= 0:
        return None, f"LIMIT must be positive, got {val}"
    if val > max_limit:
        rewritten = stripped[: m.start(1)] + str(max_limit) + stripped[m.end(1) :]
        return rewritten, None
    return stripped, None


def static_guard(query: str) -> dict[str, Any]:
    """Run Layer 1 static checks on ``query``."""
    if not query or not query.strip():
        return {"allowed": False, "layer": "static", "reason": "Empty query", "query": query}

    cleaned = strip_comments_and_strings(query).strip()
    if not cleaned:
        return {"allowed": False, "layer": "static", "reason": "Query contains only comments", "query": query}

    # Reject multiple statements (any ';' before the very end)
    body = cleaned.rstrip(";").strip()
    if ";" in body:
        return {"allowed": False, "layer": "static", "reason": "Multiple statements (';') not allowed", "query": query}

    # Reject LOAD CSV and apoc.*/dbms.*/gds.*
    if re.search(r"\bLOAD\s+CSV\b", body, flags=re.IGNORECASE):
        return {"allowed": False, "layer": "static", "reason": "Forbidden clause: LOAD CSV", "query": query}
    if re.search(r"\b(apoc|dbms|gds)\s*\.", body, flags=re.IGNORECASE):
        return {"allowed": False, "layer": "static", "reason": "Forbidden procedure namespace (apoc/dbms/gds)", "query": query}

    # Reject forbidden keywords
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", body, flags=re.IGNORECASE):
            return {"allowed": False, "layer": "static", "reason": f"Forbidden keyword: {kw}", "query": query}

    # First keyword must be an allowed read-clause starter
    first_tok_m = re.match(r"^\s*([A-Za-z_]+)", body)
    if not first_tok_m or first_tok_m.group(1).upper() not in {"MATCH", "OPTIONAL", "UNWIND", "WITH"}:
        tok = first_tok_m.group(1) if first_tok_m else ""
        return {"allowed": False, "layer": "static", "reason": f"Query must start with read clause, got {tok!r}", "query": query}

    if not re.search(r"\bRETURN\b", body, flags=re.IGNORECASE):
        return {"allowed": False, "layer": "static", "reason": "Read query must contain RETURN", "query": query}

    # Validate node labels and track variable -> labels bindings
    var_labels: dict[str, set[str]] = {}
    for m in re.finditer(
        r"\(\s*([A-Za-z_][A-Za-z0-9_]*)?\s*((?::\s*[A-Za-z_][A-Za-z0-9_]*)+)([^)]*)\)",
        body,
    ):
        var_name = m.group(1)
        labels_part = m.group(2)
        inner_rest = m.group(3)
        lbls = re.findall(r":\s*([A-Za-z_][A-Za-z0-9_]*)", labels_part)
        for lbl in lbls:
            if lbl not in ALLOWED_LABELS:
                return {"allowed": False, "layer": "static", "reason": f"Unauthorized node label: {lbl}", "query": query}
            if var_name:
                var_labels.setdefault(var_name, set()).add(lbl)
        # Validate inline map properties inside (var:Label {prop: ...})
        allowed_for_node = frozenset().union(*(LABEL_PROPERTIES[l] for l in lbls))
        for brace_m in re.finditer(r"\{([^}]*)\}", inner_rest):
            for prop_m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:", brace_m.group(1)):
                prop = prop_m.group(1)
                if prop not in allowed_for_node:
                    return {
                        "allowed": False,
                        "layer": "static",
                        "reason": f"Unauthorized property {prop!r} for label(s) {lbls}",
                        "query": query,
                    }

    # Validate relationship types: [:TYPE ...] or [r:TYPE ...]
    for m in re.finditer(r"\[\s*[A-Za-z_0-9]*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", body):
        rtype = m.group(1)
        if rtype not in ALLOWED_REL_TYPES:
            return {"allowed": False, "layer": "static", "reason": f"Unauthorized relationship type: {rtype}", "query": query}

    # Validate property keys: var.prop (per bound label when known, else global allowlist)
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b", body):
        var_name, prop = m.group(1), m.group(2)
        if var_name in var_labels:
            allowed_props = frozenset().union(*(LABEL_PROPERTIES[l] for l in var_labels[var_name]))
            if prop not in allowed_props:
                return {
                    "allowed": False,
                    "layer": "static",
                    "reason": f"Unauthorized property {prop!r} for label(s) {sorted(var_labels[var_name])}",
                    "query": query,
                }
        elif prop not in ALLOWED_PROPERTIES:
            return {"allowed": False, "layer": "static", "reason": f"Unauthorized property key: {prop}", "query": query}

    # Validate any remaining map-literal property keys outside node patterns
    for brace_m in re.finditer(r"\{([^}]*)\}", body):
        for prop_m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:", brace_m.group(1)):
            prop = prop_m.group(1)
            if prop not in ALLOWED_PROPERTIES:
                return {"allowed": False, "layer": "static", "reason": f"Unauthorized property key: {prop}", "query": query}

    rewritten, lim_err = _enforce_limit(query)
    if lim_err or rewritten is None:
        return {"allowed": False, "layer": "static", "reason": lim_err or "Invalid LIMIT", "query": query}

    return {"allowed": True, "layer": "none", "reason": "Passed static guard", "query": rewritten}


def explain_guard(driver: Any, query: str, database: str = "neo4j") -> dict[str, Any]:
    """Run Layer 2 server ``EXPLAIN`` check requiring ``query_type == 'r'``."""
    try:
        with driver.session(database=database) as session:
            res = session.run(f"EXPLAIN {query}")
            summary = res.consume()
            qtype = getattr(summary, "query_type", None)
            if qtype != "r":
                return {
                    "allowed": False,
                    "layer": "explain",
                    "reason": f"EXPLAIN query_type={qtype!r} (expected 'r')",
                    "query": query,
                }
            return {"allowed": True, "layer": "none", "reason": "Passed EXPLAIN guard", "query": query}
    except Exception as exc:
        return {"allowed": False, "layer": "explain", "reason": f"EXPLAIN failed: {exc}", "query": query}


def execute_guarded(
    driver: Any,
    query: str,
    params: Optional[dict[str, Any]] = None,
    database: str = "neo4j",
    timeout_s: float = 5.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all 3 layers: static -> EXPLAIN -> execute_read with timeout."""
    v1 = static_guard(query)
    if not v1["allowed"]:
        return v1, []

    safe_query = v1["query"]
    v2 = explain_guard(driver, safe_query, database=database)
    if not v2["allowed"]:
        return v2, []

    try:
        @unit_of_work(timeout=timeout_s)
        def _run_read(tx: Any) -> list[dict[str, Any]]:
            return tx.run(safe_query, **(params or {})).data()

        with driver.session(database=database) as session:
            rows = session.execute_read(_run_read)
        return {"allowed": True, "layer": "none", "reason": "ok", "query": safe_query}, rows
    except Exception as exc:
        return {
            "allowed": False,
            "layer": "execute",
            "reason": f"Execution failed: {exc}",
            "query": safe_query,
        }, []


def keyword_only_guard(query: str) -> dict[str, Any]:
    """Naive comparison baseline: blocks only CREATE/MERGE/DELETE/SET/DROP."""
    if not query or not query.strip():
        return {"allowed": False, "layer": "static", "reason": "Empty query", "query": query}
    for kw in ("CREATE", "MERGE", "DELETE", "SET", "DROP"):
        if re.search(rf"\b{kw}\b", query, flags=re.IGNORECASE):
            return {"allowed": False, "layer": "static", "reason": f"Blocked keyword: {kw}", "query": query}
    return {"allowed": True, "layer": "none", "reason": "Passed keyword-only guard", "query": query}
