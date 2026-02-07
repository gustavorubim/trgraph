"""Summarize OAT study runs into decisions, tables, and markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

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

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize study outputs and create report artifacts.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="configs/studies/dgraphfin_oat.yaml",
        help="Path to study YAML manifest.",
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

    report_file = Path("docs/studies/dgraphfin_oat_report.md")
    _write_report(
        report_file,
        manifest,
        baseline_screen,
        baseline_confirm,
        promoted,
        decisions,
        cumulative_rows,
    )

    print(f"Saved: {decisions_file}")
    print(f"Saved: {report_file}")


if __name__ == "__main__":
    main()
