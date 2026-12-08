"""Evidence ledger and environment capture utilities (Section 6.8).

Every evaluation script appends one row per metric to ``results/evidence_ledger.csv``
so that every reported number is traceable to its source file, CLI command,
git commit, and timestamp.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Optional

import psutil
import yaml

LEDGER_COLUMNS = [
    "claim_id",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "n",
    "source_file",
    "command",
    "git_commit",
    "timestamp",
]

TRACKED_PACKAGES = [
    "requests",
    "pydantic",
    "pyyaml",
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "neo4j",
    "pytest",
    "sentence-transformers",
    "faiss-cpu",
    "psutil",
]


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration from ``config_path``."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_git_commit() -> str:
    """Return the current short git commit hash, or ``'uncommitted'`` if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        return commit if commit else "uncommitted"
    except (subprocess.SubprocessError, FileNotFoundError):
        return "uncommitted"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (seconds precision)."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def append_ledger(
    claim_id: str,
    metric: str,
    value: Any,
    source_file: str,
    command: str,
    ci_low: Optional[Any] = None,
    ci_high: Optional[Any] = None,
    n: Optional[int] = None,
    ledger_path: str | Path = "results/evidence_ledger.csv",
    git_commit: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Path:
    """Append a single metric row to ``results/evidence_ledger.csv``.

    Creates the file with ``LEDGER_COLUMNS`` header if it does not yet exist.
    """
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    row = {
        "claim_id": claim_id,
        "metric": metric,
        "value": "" if value is None else value,
        "ci_low": "" if ci_low is None else ci_low,
        "ci_high": "" if ci_high is None else ci_high,
        "n": "" if n is None else n,
        "source_file": source_file,
        "command": command,
        "git_commit": git_commit if git_commit is not None else get_git_commit(),
        "timestamp": timestamp if timestamp is not None else utc_now_iso(),
    }

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return path


def _detect_neo4j_version(uri: str, user: str, password: Optional[str]) -> str:
    """Query Neo4j server version if credentials are available, else return status string."""
    if not password:
        return "not_connected (NEO4J_PASSWORD not set)"
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            with driver.session() as session:
                rec = session.run(
                    "CALL dbms.components() YIELD name, versions "
                    "RETURN name, versions[0] AS version LIMIT 1"
                ).single()
                if rec:
                    return f"{rec['name']} {rec['version']}"
                return "unknown"
        finally:
            driver.close()
    except Exception as exc:  # pragma: no cover - depends on live Neo4j
        return f"not_connected ({type(exc).__name__})"


def capture_environment(
    out_path: str | Path = "results/environment.json",
    config_path: str | Path = "config.yaml",
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    check_neo4j: bool = False,
) -> dict[str, Any]:
    """Capture Python/package versions, OS, hardware, Neo4j, model ID, and seed to JSON."""
    cfg = load_config(config_path) if Path(config_path).exists() else {}
    llm_cfg = cfg.get("llm", {})
    neo4j_cfg = cfg.get("neo4j", {})

    packages: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = "not_installed"

    neo4j_version = "not_checked"
    if check_neo4j:
        neo4j_version = _detect_neo4j_version(
            uri=neo4j_cfg.get("uri", "bolt://localhost:7687"),
            user=neo4j_cfg.get("user", "neo4j"),
            password=os.environ.get("NEO4J_PASSWORD"),
        )

    mem = psutil.virtual_memory()
    env_info: dict[str, Any] = {
        "date": utc_now_iso(),
        "seed": cfg.get("seed", 42),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu": {
            "processor": platform.processor() or platform.machine(),
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
        },
        "ram_gb": round(mem.total / (1024 ** 3), 2),
        "neo4j_version": neo4j_version,
        "provider": provider or llm_cfg.get("provider", "unset"),
        "model_id": model_id or llm_cfg.get("model", "unset"),
        "packages": packages,
        "git_commit": get_git_commit(),
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2)
    return env_info


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroImmunoGraph ledger & environment helper.")
    ap.add_argument("--capture-env", action="store_true", help="Write environment.json")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/environment.json")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--check-neo4j", action="store_true")
    args = ap.parse_args()

    if args.capture_env:
        info = capture_environment(
            out_path=args.out,
            config_path=args.config,
            provider=args.provider,
            model_id=args.model,
            check_neo4j=args.check_neo4j,
        )
        print(f"Wrote {args.out} (Python {info['python_version']}, seed={info['seed']})")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
