"""Score human-labeled conflict review sheet (Section 6.4).

Reads ``results/conflict_review.csv`` after manual annotation of ``human_label``
(allowed: ``genuine``, ``context_dependent``, ``extraction_error``, ``other``)
and computes counts and shares.
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from src.ledger import append_ledger, load_config

ALLOWED_LABELS = ("genuine", "context_dependent", "extraction_error", "other")


def score_review_csv(review_path: str | Path) -> dict[str, Any]:
    """Compute counts and shares of each ``human_label`` in ``review_path``."""
    p = Path(review_path)
    if not p.exists() or p.stat().st_size == 0:
        raise SystemExit(f"Conflict review file missing or empty: {p}")

    with open(p, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise SystemExit(f"No rows in {p} to score.")

    counts: Counter[str] = Counter()
    unlabeled = 0
    invalid: list[str] = []

    for row in rows:
        lbl = (row.get("human_label") or "").strip().lower()
        if not lbl:
            unlabeled += 1
            continue
        if lbl not in ALLOWED_LABELS:
            invalid.append(lbl)
            continue
        counts[lbl] += 1

    if invalid:
        raise SystemExit(f"Invalid human_label values found: {sorted(set(invalid))}. Allowed: {ALLOWED_LABELS}")

    labeled_total = sum(counts.values())
    if labeled_total == 0:
        raise SystemExit("No human_label entries filled in yet (NOT RUN).")

    shares = {lbl: round(counts[lbl] / labeled_total, 6) for lbl in ALLOWED_LABELS}
    return {
        "n_total_rows": len(rows),
        "n_labeled": labeled_total,
        "n_unlabeled": unlabeled,
        "counts": {lbl: counts[lbl] for lbl in ALLOWED_LABELS},
        "shares": shares,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score human-annotated conflict_review.csv.")
    ap.add_argument("--in", dest="in_path", default="results/conflict_review.csv")
    ap.add_argument("--out", default="results/conflict_review_summary.json")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-ledger", action="store_true")
    args = ap.parse_args()

    summary = score_review_csv(args.in_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.no_ledger:
        cfg = load_config(args.config) if Path(args.config).exists() else {}
        cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
        ledger_path = cfg.get("paths", {}).get("ledger_csv", "results/evidence_ledger.csv")
        for lbl, share in summary["shares"].items():
            append_ledger(
                claim_id=f"RQ2_review_{lbl}",
                metric="human_label_share",
                value=share,
                n=summary["n_labeled"],
                source_file=str(out),
                command=cmd_str,
                ledger_path=ledger_path,
            )

    print(f"Scored {summary['n_labeled']} labeled conflict pairs: {summary['shares']}")


if __name__ == "__main__":
    main()
