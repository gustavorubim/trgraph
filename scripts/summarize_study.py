"""Summarize OAT study runs into decisions, tables, and markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_study import (  # noqa: E402
    determine_promoted_interventions,
    evaluate_confirm_decisions,
    filter_rows,
    load_manifest,
    load_runs,
    mean_metric,
)


def _fmt(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _baseline_summary(rows: list[dict[str, str]], stage: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for config_key in ["official", "temporal"]:
        sel = filter_rows(rows, stage=stage, mode="baseline", config_key=config_key)
        out[config_key] = {
            "ap": mean_metric(sel, "ap"),
            "auroc": mean_metric(sel, "auroc"),
            "f1": mean_metric(sel, "f1"),
            "recall@100": mean_metric(sel, "recall@100"),
            "recall@1000": mean_metric(sel, "recall@1000"),
        }
    return out


def _write_decisions_json(
    path: Path,
    manifest: dict[str, Any],
    promoted: list[str],
    decisions: dict[str, dict[str, Any]],
    final_label: str,
) -> None:
    kept = [iid for iid, d in decisions.items() if d.get("keep")]
    ranked = sorted(
        kept,
        key=lambda iid: (
            decisions[iid].get("official_ap_delta", float("-inf")),
            decisions[iid].get("official_recall100_delta", float("-inf")),
        ),
        reverse=True,
    )
    payload = {
        "study_name": manifest["study_name"],
        "promoted_interventions": promoted,
        "confirm_decisions": decisions,
        "kept_interventions": kept,
        "ranked_kept_interventions": ranked,
        "final_cumulative_label": final_label,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_cumulative_path(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_report(
    report_path: Path,
    manifest: dict[str, Any],
    baseline_screen: dict[str, dict[str, float]],
    baseline_confirm: dict[str, dict[str, float]],
    promoted: list[str],
    decisions: dict[str, dict[str, Any]],
    cumulative_rows: list[dict[str, str]],
    plot_paths: list[Path],
) -> None:
    lines: list[str] = []
    lines.append(f"# Study Report: {manifest['study_name']}")
    lines.append("")
    lines.append("## Baseline Metrics (Screen)")
    lines.append("")
    lines.append("| Split | AP | AUROC | F1 | Recall@100 | Recall@1000 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split in ["official", "temporal"]:
        m = baseline_screen[split]
        lines.append(
            f"| {split} | {_fmt(m['ap'])} | {_fmt(m['auroc'])} | {_fmt(m['f1'])} | "
            f"{_fmt(m['recall@100'])} | {_fmt(m['recall@1000'])} |"
        )
    lines.append("")
    lines.append("## Baseline Metrics (Confirm)")
    lines.append("")
    lines.append("| Split | AP | AUROC | F1 | Recall@100 | Recall@1000 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for split in ["official", "temporal"]:
        m = baseline_confirm[split]
        lines.append(
            f"| {split} | {_fmt(m['ap'])} | {_fmt(m['auroc'])} | {_fmt(m['f1'])} | "
            f"{_fmt(m['recall@100'])} | {_fmt(m['recall@1000'])} |"
        )
    lines.append("")
    lines.append("## Promotions After Screen")
    lines.append("")
    if promoted:
        for iid in promoted:
            lines.append(f"- `{iid}`")
    else:
        lines.append("- None")
    lines.append("")
    lines.append("## Confirm Decisions")
    lines.append("")
    lines.append("| Intervention | Keep | Official dAP | Temporal dAP | Official dRecall@100 | Official seed wins |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for iid, d in sorted(decisions.items()):
        lines.append(
            f"| {iid} | {d.get('keep')} | {_fmt(float(d.get('official_ap_delta', math.nan)))} | "
            f"{_fmt(float(d.get('temporal_ap_delta', math.nan)))} | "
            f"{_fmt(float(d.get('official_recall100_delta', math.nan)))} | "
            f"{d.get('official_seed_wins', 'nan')} |"
        )
    lines.append("")
    lines.append("## Cumulative Greedy Path")
    lines.append("")
    if cumulative_rows:
        lines.append("| Step | Candidate | Accepted | Incremental Official dAP | Incremental Temporal dAP | Current Label |")
        lines.append("|---:|---|---:|---:|---:|---|")
        for row in cumulative_rows:
            lines.append(
                f"| {row.get('step')} | {row.get('candidate')} | {row.get('accepted')} | "
                f"{_fmt(float(row.get('inc_official_ap', 'nan')))} | "
                f"{_fmt(float(row.get('inc_temporal_ap', 'nan')))} | "
                f"{row.get('current_label_after_step')} |"
            )
    else:
        lines.append("No cumulative path found. Run `scripts/run_study.py --stage cumulative` first.")
    lines.append("")
    lines.append("## Study Plots")
    lines.append("")
    if plot_paths:
        for path in plot_paths:
            lines.append(f"- `{path.as_posix()}`")
    else:
        lines.append("No plots generated (likely due to missing run data).")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _plot_screen_official_ap_delta(
    figure_dir: Path,
    rows: list[dict[str, str]],
    interventions: list[str],
) -> Path | None:
    baseline_rows = filter_rows(rows, stage="screen", mode="baseline", config_key="official")
    baseline_ap = mean_metric(baseline_rows, "ap")
    if math.isnan(baseline_ap):
        return None

    names: list[str] = []
    deltas: list[float] = []
    for iid in interventions:
        sel = filter_rows(rows, stage="screen", mode="independent", intervention_id=iid, config_key="official")
        ap = mean_metric(sel, "ap")
        if math.isnan(ap):
            continue
        names.append(iid)
        deltas.append(ap - baseline_ap)

    if not names:
        return None

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#2e7d32" if d >= 0 else "#c62828" for d in deltas]
    ax.bar(range(len(names)), deltas, color=colors)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_ylabel("AP delta vs screen baseline")
    ax.set_title("Screen Stage: Official AP Deltas")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = figure_dir / "screen_official_ap_delta.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_confirm_decision_deltas(figure_dir: Path, decisions: dict[str, dict[str, Any]]) -> list[Path]:
    if not decisions:
        return []

    items = sorted(decisions.items())
    names = [k for k, _ in items]
    off = [_safe_float(v.get("official_ap_delta")) for _, v in items]
    tmp = [_safe_float(v.get("temporal_ap_delta")) for _, v in items]
    r100 = [_safe_float(v.get("official_recall100_delta")) for _, v in items]
    keep = [bool(v.get("keep")) for _, v in items]
    colors = ["#2e7d32" if k else "#c62828" for k in keep]

    outputs: list[Path] = []

    def _bar_plot(values: list[float], ylabel: str, title: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(range(len(names)), values, color=colors)
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        out = figure_dir / filename
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        outputs.append(out)

    _bar_plot(off, "Official AP delta", "Confirm Stage: Official AP Delta by Intervention", "confirm_official_ap_delta.png")
    _bar_plot(tmp, "Temporal AP delta", "Confirm Stage: Temporal AP Delta by Intervention", "confirm_temporal_ap_delta.png")
    _bar_plot(
        r100,
        "Official Recall@100 delta",
        "Confirm Stage: Official Recall@100 Delta by Intervention",
        "confirm_official_recall100_delta.png",
    )
    return outputs


def _plot_cumulative_progress(figure_dir: Path, cumulative_rows: list[dict[str, str]]) -> Path | None:
    if not cumulative_rows:
        return None

    steps: list[int] = []
    off: list[float] = []
    tmp: list[float] = []
    labels: list[str] = []
    for row in cumulative_rows:
        s = int(row.get("step", 0))
        steps.append(s)
        off.append(_safe_float(row.get("inc_official_ap")))
        tmp.append(_safe_float(row.get("inc_temporal_ap")))
        labels.append(str(row.get("candidate")))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(steps, off, marker="o", label="Official incremental AP")
    ax.plot(steps, tmp, marker="o", label="Temporal incremental AP")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(steps)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Incremental AP delta")
    ax.set_title("Cumulative Stage: Incremental AP by Added Intervention")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = figure_dir / "cumulative_incremental_ap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _generate_plots(
    figure_dir: Path,
    rows: list[dict[str, str]],
    decisions: dict[str, dict[str, Any]],
    cumulative_rows: list[dict[str, str]],
    interventions: list[str],
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    p = _plot_screen_official_ap_delta(figure_dir, rows, interventions)
    if p is not None:
        outputs.append(p)

    outputs.extend(_plot_confirm_decision_deltas(figure_dir, decisions))

    p = _plot_cumulative_progress(figure_dir, cumulative_rows)
    if p is not None:
        outputs.append(p)

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize study outputs and create report artifacts.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="configs/studies/dgraphfin_oat.yaml",
        help="Path to study YAML manifest.",
    )
    parser.add_argument(
        "--plot-dir",
        type=str,
        default=None,
        help="Optional output directory for study plots. Default: <results_root>/plots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    results_root = Path(manifest["execution"]["results_root"])
    runs_csv = results_root / "runs.csv"
    rows = load_runs(runs_csv)

    promoted = determine_promoted_interventions(manifest, rows)
    decisions = evaluate_confirm_decisions(manifest, rows)
    baseline_screen = _baseline_summary(rows, "screen")
    baseline_confirm = _baseline_summary(rows, "confirm")
    cumulative_path_file = results_root / "cumulative_path.csv"
    cumulative_rows = _load_cumulative_path(cumulative_path_file)
    final_label = cumulative_rows[-1]["current_label_after_step"] if cumulative_rows else "baseline"

    decisions_file = results_root / "decisions.json"
    _write_decisions_json(decisions_file, manifest, promoted, decisions, final_label)

    figure_dir = Path(args.plot_dir) if args.plot_dir else (results_root / "plots")
    plot_paths = _generate_plots(
        figure_dir=figure_dir,
        rows=rows,
        decisions=decisions,
        cumulative_rows=cumulative_rows,
        interventions=list(manifest["interventions"].keys()),
    )

    report_file = Path("docs/studies/dgraphfin_oat_report.md")
    _write_report(
        report_file,
        manifest,
        baseline_screen,
        baseline_confirm,
        promoted,
        decisions,
        cumulative_rows,
        plot_paths,
    )

    print(f"Saved: {decisions_file}")
    if plot_paths:
        print(f"Saved plots ({len(plot_paths)}): {figure_dir}")
    print(f"Saved: {report_file}")


if __name__ == "__main__":
    main()
