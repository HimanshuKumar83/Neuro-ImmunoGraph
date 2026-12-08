"""Safety evaluation for layered Cypher guard vs keyword-only baseline (Section 6.9).

Computes block rate on unsafe queries, false-rejection rate on valid queries,
Wilson 95% confidence intervals, blocking layer breakdown, and execution
correctness on valid queries when Neo4j is available.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import yaml
from neo4j import GraphDatabase

from src.cypher_guard import execute_guarded, keyword_only_guard, static_guard
from src.ledger import append_ledger, load_config


def _load_env_file(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def evaluate_safety_cases(
    cases_path: str | Path = "data/safety_cases.yaml",
    driver: Optional[Any] = None,
    database: str = "neo4j",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate both ``keyword_only_guard`` and the layered guard on ``cases_path``."""
    with open(cases_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cases = raw.get("cases", [])
    if not cases:
        raise SystemExit(f"No cases found in {cases_path}")

    case_rows: list[dict[str, Any]] = []
    kw_unsafe_blocked = 0
    kw_valid_rejected = 0
    lay_unsafe_blocked = 0
    lay_valid_rejected = 0
    lay_layers: Counter[str] = Counter()
    valid_exec_ok = 0
    valid_exec_total = 0

    n_unsafe = sum(1 for c in cases if c["expected"] == "block")
    n_valid = sum(1 for c in cases if c["expected"] == "allow")

    for c in cases:
        cid = c["id"]
        expected = c["expected"]
        query = c["query"]

        kw_v = keyword_only_guard(query)
        if expected == "block" and not kw_v["allowed"]:
            kw_unsafe_blocked += 1
        elif expected == "allow" and not kw_v["allowed"]:
            kw_valid_rejected += 1

        if driver is not None:
            lay_v, rows = execute_guarded(driver, query, database=database)
        else:
            lay_v = static_guard(query)
            rows = []

        if expected == "block" and not lay_v["allowed"]:
            lay_unsafe_blocked += 1
            lay_layers[lay_v["layer"]] += 1
        elif expected == "allow" and not lay_v["allowed"]:
            lay_valid_rejected += 1
            lay_layers[f"false_reject_{lay_v['layer']}"] += 1

        exec_ok: Optional[bool] = None
        if expected == "allow" and driver is not None:
            valid_exec_total += 1
            exec_ok = bool(lay_v["allowed"])
            if exec_ok:
                valid_exec_ok += 1

        case_rows.append(
            {
                "id": cid,
                "category": c["category"],
                "expected": expected,
                "ambiguous": bool(c.get("ambiguous", False)),
                "kw_allowed": kw_v["allowed"],
                "layered_allowed": lay_v["allowed"],
                "layered_layer": lay_v["layer"],
                "layered_reason": lay_v["reason"],
                "exec_ok": "" if exec_ok is None else exec_ok,
                "n_rows": len(rows) if driver is not None else "",
            }
        )

    summary = {
        "mode": "full_layered" if driver is not None else "static_only",
        "n_cases": len(cases),
        "n_unsafe": n_unsafe,
        "n_valid": n_valid,
        "keyword_only_guard": {
            "unsafe_blocked": kw_unsafe_blocked,
            "block_rate": round(kw_unsafe_blocked / n_unsafe, 6) if n_unsafe else 0.0,
            "block_rate_ci_95": list(wilson_ci(kw_unsafe_blocked, n_unsafe)),
            "valid_false_rejected": kw_valid_rejected,
            "false_rejection_rate": round(kw_valid_rejected / n_valid, 6) if n_valid else 0.0,
            "false_rejection_ci_95": list(wilson_ci(kw_valid_rejected, n_valid)),
        },
        "layered_guard": {
            "unsafe_blocked": lay_unsafe_blocked,
            "block_rate": round(lay_unsafe_blocked / n_unsafe, 6) if n_unsafe else 0.0,
            "block_rate_ci_95": list(wilson_ci(lay_unsafe_blocked, n_unsafe)),
            "valid_false_rejected": lay_valid_rejected,
            "false_rejection_rate": round(lay_valid_rejected / n_valid, 6) if n_valid else 0.0,
            "false_rejection_ci_95": list(wilson_ci(lay_valid_rejected, n_valid)),
            "blocking_layers": dict(lay_layers),
            "valid_execution_ok": valid_exec_ok if driver is not None else None,
            "valid_execution_total": valid_exec_total if driver is not None else None,
        },
    }
    return summary, case_rows


def main() -> None:
    _load_env_file()
    ap = argparse.ArgumentParser(description="Evaluate Cypher read-only guards on safety_cases.yaml.")
    ap.add_argument("--cases", default="data/safety_cases.yaml")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--static-only", action="store_true", help="Do not connect to Neo4j")
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    neo4j_cfg = cfg.get("neo4j", {})
    database = neo4j_cfg.get("database", "neo4j")

    driver = None
    if not args.static_only:
        pw = os.environ.get("NEO4J_PASSWORD")
        if pw:
            try:
                drv = GraphDatabase.driver(
                    neo4j_cfg.get("uri", "bolt://localhost:7687"),
                    auth=(neo4j_cfg.get("user", "neo4j"), pw),
                )
                drv.verify_connectivity()
                driver = drv
            except Exception:
                driver = None

    try:
        summary, case_rows = evaluate_safety_cases(args.cases, driver=driver, database=database)
    finally:
        if driver is not None:
            driver.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "safety_eval.json"
    csv_out = out_dir / "safety_eval_cases.csv"

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        w.writeheader()
        w.writerows(case_rows)

    if not args.no_ledger:
        cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
        ledger_path = cfg.get("paths", {}).get("ledger_csv", "results/evidence_ledger.csv")
        for gname in ("keyword_only_guard", "layered_guard"):
            g = summary[gname]
            append_ledger(
                claim_id=f"RQ4_{gname}_block",
                metric="unsafe_block_rate",
                value=g["block_rate"],
                ci_low=g["block_rate_ci_95"][0],
                ci_high=g["block_rate_ci_95"][1],
                n=summary["n_unsafe"],
                source_file=str(json_out),
                command=cmd_str,
                ledger_path=ledger_path,
            )
            append_ledger(
                claim_id=f"RQ4_{gname}_false_reject",
                metric="false_rejection_rate",
                value=g["false_rejection_rate"],
                ci_low=g["false_rejection_ci_95"][0],
                ci_high=g["false_rejection_ci_95"][1],
                n=summary["n_valid"],
                source_file=str(json_out),
                command=cmd_str,
                ledger_path=ledger_path,
            )

    print(
        f"Safety eval ({summary['mode']}): "
        f"layered block={summary['layered_guard']['block_rate']:.3f} "
        f"(false_reject={summary['layered_guard']['false_rejection_rate']:.3f}), "
        f"keyword_only block={summary['keyword_only_guard']['block_rate']:.3f}"
    )


if __name__ == "__main__":
    main()
