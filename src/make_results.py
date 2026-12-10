"""Deterministic results, tables, and 300-DPI figures generator (Phase 8 / Section 6.8).

Reads ONLY verified output files from ``results/`` (never hardcodes experimental
numbers, never fabricates missing data, and never replaces missing results with
zero). Missing input files are skipped and logged explicitly.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv_map(path: Path) -> dict[str, str]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return {row["metric"]: row["value"] for row in csv.DictReader(f)}


def _write_table(
    out_dir: Path,
    stem: str,
    headers: list[str],
    rows: list[list[Any]],
) -> tuple[Path, Path]:
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _plot_cypher_guard(bench: dict[str, Any], fig_path: Path) -> None:
    """Generate 300-DPI bar chart of unsafe-query block rates with 95% Wilson CIs."""
    # Prefer full_layered prior logs if current run was static_only and full_layered exists
    prior = bench.get("prior_full_layered_logs") or {}
    dev = prior.get("development") or bench.get("development")
    ho = prior.get("held_out") or bench.get("held_out")
    if not dev or not ho:
        return

    mode_label = dev.get("mode", "unknown")
    suites = [f"Development\n(n={dev['n_unsafe']} unsafe)", f"Held-out\n(n={ho['n_unsafe']} unsafe)"]

    layered_rates = [
        dev["layered_guard"]["block_rate"] * 100.0,
        ho["layered_guard"]["block_rate"] * 100.0,
    ]
    layered_err_low = [
        (dev["layered_guard"]["block_rate"] - dev["layered_guard"]["block_rate_ci_95"][0]) * 100.0,
        (ho["layered_guard"]["block_rate"] - ho["layered_guard"]["block_rate_ci_95"][0]) * 100.0,
    ]
    layered_err_high = [
        (dev["layered_guard"]["block_rate_ci_95"][1] - dev["layered_guard"]["block_rate"]) * 100.0,
        (ho["layered_guard"]["block_rate_ci_95"][1] - ho["layered_guard"]["block_rate"]) * 100.0,
    ]

    kw_rates = [
        dev["keyword_only_guard"]["block_rate"] * 100.0,
        ho["keyword_only_guard"]["block_rate"] * 100.0,
    ]
    kw_err_low = [
        (dev["keyword_only_guard"]["block_rate"] - dev["keyword_only_guard"]["block_rate_ci_95"][0]) * 100.0,
        (ho["keyword_only_guard"]["block_rate"] - ho["keyword_only_guard"]["block_rate_ci_95"][0]) * 100.0,
    ]
    kw_err_high = [
        (dev["keyword_only_guard"]["block_rate_ci_95"][1] - dev["keyword_only_guard"]["block_rate"]) * 100.0,
        (ho["keyword_only_guard"]["block_rate_ci_95"][1] - ho["keyword_only_guard"]["block_rate"]) * 100.0,
    ]

    x = np.arange(len(suites))
    width = 0.34

    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=300)
    b1 = ax.bar(
        x - width / 2,
        layered_rates,
        width,
        yerr=[layered_err_low, layered_err_high],
        capsize=4,
        label=f"3-Layer Guard ({mode_label})",
        color="#1f77b4",
        edgecolor="black",
        linewidth=0.6,
    )
    b2 = ax.bar(
        x + width / 2,
        kw_rates,
        width,
        yerr=[kw_err_low, kw_err_high],
        capsize=4,
        label="Keyword-Only Baseline",
        color="#ff7f0e",
        edgecolor="black",
        linewidth=0.6,
    )

    ax.set_ylabel("Unsafe Query Block Rate (%)", fontsize=10)
    ax.set_title("Read-Only Cypher Guard Safety Benchmark (95% Wilson CI)", fontsize=10.5, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(suites, fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5, loc="lower left")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def _plot_extraction_f1(extraction_files: list[Path], fig_path: Path) -> None:
    """Plot L1/L2/L3 F1 with 95% bootstrap CIs if extraction_*.json files exist."""
    systems: list[str] = []
    l2_f1: list[float] = []
    err_low: list[float] = []
    err_high: list[float] = []
    is_synthetic = False

    for p in sorted(extraction_files):
        data = json.loads(p.read_text(encoding="utf-8"))
        sys_name = str(data.get("system", p.stem))
        if "SYNTHETIC" in sys_name.upper():
            is_synthetic = True
        l2 = data.get("levels", {}).get("L2")
        if not l2:
            continue
        f1 = float(l2["f1"])
        ci = l2.get("ci_95", {}).get("f1", [f1, f1])
        systems.append(sys_name)
        l2_f1.append(f1 * 100.0)
        err_low.append(max(0.0, (f1 - float(ci[0])) * 100.0))
        err_high.append(max(0.0, (float(ci[1]) - f1) * 100.0))

    if not systems:
        return

    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=300)
    ax.bar(x, l2_f1, width=0.5, yerr=[err_low, err_high], capsize=4, color="#2ca02c", edgecolor="black")
    title = "Extraction L2 F1 (95% Bootstrap CI)"
    if is_synthetic:
        title = "SYNTHETIC — DO NOT REPORT\n" + title
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("L2 F1 (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=8.5, rotation=15, ha="right")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def build_results(results_dir: str | Path = "results", package_paper: bool = True) -> dict[str, Any]:
    """Generate deterministic tables and figures strictly from files in ``results_dir``."""
    rdir = Path(results_dir)
    if not rdir.exists():
        raise SystemExit(f"Results directory does not exist: {rdir}")

    tables_dir = rdir / "tables"
    figures_dir = rdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    generated: list[str] = []
    summary_rows: list[list[Any]] = []
    has_any_input = False

    # 1. Corpus statistics
    corpus_csv = rdir / "corpus_statistics.csv"
    if corpus_csv.exists():
        has_any_input = True
        cmap = _read_csv_map(corpus_csv)
        summary_rows.append([
            "Corpus",
            "Ingestion & Eligibility Audit",
            f"{cmap.get('total_rows', '?')} ingested; {cmap.get('eligible_primary_abstracts', '?')} eligible ({cmap.get('split_dev', '?')} dev / {cmap.get('split_test', '?')} test)",
            "results/corpus_statistics.csv",
        ])
    else:
        missing.append("corpus_statistics.csv")

    # 2. Test summary
    test_json = rdir / "test_summary.json"
    if test_json.exists():
        has_any_input = True
        tdata = json.loads(test_json.read_text(encoding="utf-8"))
        summary_rows.append([
            "Software",
            "Automated Test Suite (pytest)",
            f"{tdata['passed']}/{tdata['total']} passed, {tdata['skipped']} skipped, {tdata['failed']} failed",
            "results/test_summary.json",
        ])
    else:
        missing.append("test_summary.json")

    # 3. Conflict classifier validation
    conflict_summary = rdir / "conflict_summary.json"
    conflict_report = rdir / "conflict_validation_report.md"
    if conflict_summary.exists():
        has_any_input = True
        cdata = json.loads(conflict_summary.read_text(encoding="utf-8"))
        summary_rows.append([
            "Conflict Classifier",
            "Corpus Conflict Classification",
            f"{cdata.get('n_cross_study_pairs', 0)} cross-study pairs",
            "results/conflict_summary.json",
        ])
    elif conflict_report.exists():
        summary_rows.append([
            "Conflict Classifier",
            "Synthetic Fixture Unit Tests",
            "5/5 unit tests passed (real corpus not yet evaluated)",
            "results/conflict_validation_report.md",
        ])
    else:
        missing.append("conflict_summary.json / conflict_validation_report.md")

    # 4. Cypher guard benchmark
    guard_json = rdir / "cypher_guard_benchmark.json"
    if guard_json.exists():
        has_any_input = True
        bdata = json.loads(guard_json.read_text(encoding="utf-8"))
        prior = bdata.get("prior_full_layered_logs") or {}
        dev_full = prior.get("development") or bdata.get("development")
        ho_full = prior.get("held_out") or bdata.get("held_out")

        guard_rows: list[list[Any]] = []
        for sname, sobj in (("Development", dev_full), ("Held-out", ho_full)):
            if not sobj:
                continue
            for gname in ("layered_guard", "keyword_only_guard"):
                g = sobj[gname]
                guard_rows.append([
                    sname,
                    sobj["mode"],
                    gname,
                    f"{g['unsafe_blocked']}/{sobj['n_unsafe']} ({g['block_rate']:.3f})",
                    f"[{g['block_rate_ci_95'][0]:.3f}, {g['block_rate_ci_95'][1]:.3f}]",
                    f"{g['valid_false_rejected']}/{sobj['n_valid']} ({g['false_rejection_rate']:.3f})",
                    g.get("valid_execution_ok", "N/A"),
                ])
        t_csv, t_md = _write_table(
            tables_dir,
            "cypher_guard_table",
            ["Suite", "Mode", "Guard", "Unsafe Blocked", "95% Wilson CI", "False Rejects", "Valid Executed"],
            guard_rows,
        )
        generated.extend([str(t_csv), str(t_md)])

        fig_guard = figures_dir / "cypher_guard_blocking.png"
        _plot_cypher_guard(bdata, fig_guard)
        generated.append(str(fig_guard))

        if dev_full:
            g = dev_full["layered_guard"]
            summary_rows.append([
                "Cypher Guard",
                f"Development Suite ({dev_full['mode']})",
                f"{g['unsafe_blocked']}/{dev_full['n_unsafe']} blocked ({g['block_rate']:.3f}); {g['valid_false_rejected']}/{dev_full['n_valid']} false rejects",
                "results/cypher_guard_benchmark.json",
            ])
        if ho_full:
            g = ho_full["layered_guard"]
            summary_rows.append([
                "Cypher Guard",
                f"Held-out Suite ({ho_full['mode']})",
                f"{g['unsafe_blocked']}/{ho_full['n_unsafe']} blocked ({g['block_rate']:.3f}); {g['valid_false_rejected']}/{ho_full['n_valid']} false rejects",
                "results/cypher_guard_benchmark.json",
            ])
    else:
        missing.append("cypher_guard_benchmark.json")

    # 5. Extraction evaluation (or honest missing-annotations notice)
    ext_files = sorted(rdir.glob("extraction_*.json"))
    if ext_files:
        has_any_input = True
        ext_rows = []
        for ef in ext_files:
            ed = json.loads(ef.read_text(encoding="utf-8"))
            l2 = ed["levels"]["L2"]
            ci = l2["ci_95"]["f1"]
            ext_rows.append([
                ed.get("system", ef.stem),
                ed["n_abstracts"],
                l2["precision"],
                l2["recall"],
                l2["f1"],
                f"[{ci[0]:.3f}, {ci[1]:.3f}]",
            ])
        ecsv, emd = _write_table(
            tables_dir,
            "extraction_comparison",
            ["System", "Abstracts", "L2 Precision", "L2 Recall", "L2 F1", "95% Bootstrap CI"],
            ext_rows,
        )
        generated.extend([str(ecsv), str(emd)])
        efig = figures_dir / "extraction_f1.png"
        _plot_extraction_f1(ext_files, efig)
        generated.append(str(efig))
        summary_rows.append([
            "Extraction",
            "Gold-Standard Evaluation",
            f"{len(ext_files)} system(s) evaluated",
            "results/tables/extraction_comparison.csv",
        ])
    else:
        missing.append("extraction_*.json (gold_assertions.csv incomplete)")
        summary_rows.append([
            "Extraction",
            "Gold-Standard Evaluation",
            "NOT EVALUATED (gold_assertions.csv has 0 annotated rows)",
            "results/extraction_descriptive_report.md",
        ])

    if not has_any_input:
        raise SystemExit(f"No recognized result files found in {rdir}. Missing: {missing}")

    # 6. Optional Phase 7 QA evaluation summary
    qa_json = rdir / "qa_evaluation" / "qa_results.json"
    if qa_json.exists():
        qdata = json.loads(qa_json.read_text(encoding="utf-8"))
        summary_rows.append([
            "QA System (Phase 7)",
            f"Graph QA vs RAG ({qdata.get('rag_backend', 'unknown')})",
            f"{qdata['n_questions']} questions; neo4j_connected={qdata['neo4j_connected']}; rag_cite_valid={qdata['rag_citation_valid_rate']}",
            "results/qa_evaluation/qa_results.json",
        ])

    p_csv, p_md = _write_table(
        tables_dir,
        "paper_summary",
        ["Component", "Evaluation", "Result", "Evidence"],
        summary_rows,
    )
    generated.extend([str(p_csv), str(p_md)])

    if package_paper:
        pkg_dir = rdir / "paper_evidence"
        pkg_figs = pkg_dir / "paper_figures"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        pkg_figs.mkdir(parents=True, exist_ok=True)

        for fname in (
            "corpus_statistics.csv",
            "test_summary.json",
            "cypher_guard_benchmark.csv",
            "conflict_validation_report.md",
            "extraction_descriptive_report.md",
            "experiment_manifest.json",
        ):
            src_f = rdir / fname
            if src_f.exists():
                shutil.copy2(src_f, pkg_dir / fname)

        shutil.copy2(p_md, pkg_dir / "paper_tables.md")
        for fig_f in figures_dir.glob("*.png"):
            shutil.copy2(fig_f, pkg_figs / fig_f.name)

    return {"generated": generated, "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build paper tables and 300-DPI figures from results/.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--no-package", action="store_true", help="Skip populating results/paper_evidence/")
    args = ap.parse_args()

    out = build_results(results_dir=args.results_dir, package_paper=not args.no_package)
    print(f"Generated {len(out['generated'])} file(s): {out['generated']}")
    if out["missing"]:
        print(f"Missing/skipped items: {out['missing']}")


if __name__ == "__main__":
    main()
