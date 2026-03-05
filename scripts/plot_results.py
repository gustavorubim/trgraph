"""Generate figures and tables from experiment results."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
)
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _pick_ablation_baseline(
    results: dict[str, dict],
) -> tuple[str | None, float | None, str | None]:
    """Pick a TR-GNN baseline aligned to ablation seed, if available."""
    ablation_seeds = []
    for name in results:
        m = re.match(r"ablation_.*_seed(\d+)$", name)
        if m:
            ablation_seeds.append(m.group(1))

    if ablation_seeds:
        # Prefer the most frequent ablation seed (typically only one).
        preferred_seed = max(set(ablation_seeds), key=ablation_seeds.count)
        candidate_name = f"trgnn_seed{preferred_seed}"
        candidate = results.get(candidate_name)
        if candidate and "test_metrics" in candidate:
            baseline_ap = candidate["test_metrics"].get("ap", 0.0)
            return candidate_name, baseline_ap, preferred_seed

    # Fallback: first non-ablation TR-GNN.
    for name, res in sorted(results.items()):
        if name.startswith("trgnn") and "ablation" not in name and "test_metrics" in res:
            return name, res["test_metrics"].get("ap", 0.0), None

    return None, None, None


def load_results(results_dir: Path) -> dict[str, dict]:
    """Load all JSON result files from a directory."""
    results = {}
    for path in sorted(results_dir.glob("*.json")):
        with open(path) as f:
            results[path.stem] = json.load(f)
    return results


def plot_training_curves(results: dict[str, dict], output_dir: Path):
    """Plot training loss and validation AP curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, res in results.items():
        if "history" not in res:
            continue
        h = res["history"]
        epochs = range(1, len(h["train_loss"]) + 1)
        ax1.plot(epochs, h["train_loss"], label=name)
        ax2.plot(epochs, h["val_ap"], label=name)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation AP")
    ax2.set_title("Validation Average Precision")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved training curves to {output_dir / 'training_curves.png'}")


def make_results_table(results: dict[str, dict], output_dir: Path):
    """Generate a markdown results table."""
    metrics = ["auroc", "ap", "f1", "recall@100", "recall@1000"]

    lines = ["| Model | " + " | ".join(m.upper() for m in metrics) + " |"]
    lines.append("|" + "|".join(["---"] * (len(metrics) + 1)) + "|")

    for name, res in sorted(results.items()):
        if "test_metrics" not in res:
            continue
        tm = res["test_metrics"]
        vals = [f"{tm.get(m, 0.0):.4f}" for m in metrics]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")

    table = "\n".join(lines)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "results_table.md", "w") as f:
        f.write(table)
    logger.info(f"Results table:\n{table}")


def plot_metric_comparison(results: dict[str, dict], output_dir: Path):
    """Bar chart comparing models on key metrics."""
    metrics = ["auroc", "ap", "f1"]
    model_names = []
    metric_values = {m: [] for m in metrics}

    for name, res in sorted(results.items()):
        if "test_metrics" not in res:
            continue
        model_names.append(name)
        for m in metrics:
            metric_values[m].append(res["test_metrics"].get(m, 0.0))

    if not model_names:
        logger.warning("No results to plot")
        return

    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, metric_values[m], width, label=m.upper())

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved model comparison to {output_dir / 'model_comparison.png'}")


def plot_roc_pr_curves(results: dict[str, dict], output_dir: Path):
    """Plot ROC and Precision-Recall curves with all models overlaid."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    has_data = False
    for name, res in sorted(results.items()):
        if "test_probs" not in res or "test_labels" not in res:
            continue
        probs = np.array(res["test_probs"])
        labels = np.array(res["test_labels"])
        if len(np.unique(labels)) < 2:
            continue
        has_data = True

        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc_val = roc_auc_score(labels, probs)
        ax1.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_val:.3f})")

        precision, recall, _ = precision_recall_curve(labels, probs)
        ap_val = average_precision_score(labels, probs)
        ax2.plot(recall, precision, label=f"{name} (AP={ap_val:.3f})")

    if not has_data:
        plt.close(fig)
        return

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ROC/PR curves to {output_dir / 'roc_pr_curves.png'}")


def plot_ablation_deltas(results: dict[str, dict], output_dir: Path):
    """Bar chart of delta-AP relative to the full TR-GNN model."""
    baseline_name, baseline_ap, baseline_seed = _pick_ablation_baseline(results)

    if baseline_ap is None:
        return

    ablation_names = []
    deltas = []
    for name, res in sorted(results.items()):
        if not name.startswith("ablation"):
            continue
        if baseline_seed is not None and not name.endswith(f"_seed{baseline_seed}"):
            continue
        if "test_metrics" not in res:
            continue
        ap = res["test_metrics"].get("ap", 0.0)
        delta = ap - baseline_ap
        ablation_names.append(name.replace("ablation_", ""))
        deltas.append(delta)

    if not ablation_names:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#d32f2f" if d < 0 else "#388e3c" for d in deltas]
    ax.bar(range(len(ablation_names)), deltas, color=colors)
    ax.set_xticks(range(len(ablation_names)))
    ax.set_xticklabels(ablation_names, rotation=45, ha="right")
    ax.set_ylabel("Delta AP (vs full TR-GNN)")
    ax.set_title(f"Ablation Impact on AP (baseline: {baseline_name})")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "ablation_deltas.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ablation deltas to {output_dir / 'ablation_deltas.png'}")


def plot_confusion_matrices(results: dict[str, dict], output_dir: Path):
    """Plot a grid of confusion matrix heatmaps for each model."""
    entries = []
    for name, res in sorted(results.items()):
        if "test_probs" not in res or "test_labels" not in res:
            continue
        entries.append((name, res))

    if not entries:
        return

    n = len(entries)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx, (name, res) in enumerate(entries):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        probs = np.array(res["test_probs"])
        labels = np.array(res["test_labels"])
        threshold = res.get("threshold", 0.5)
        preds = (probs >= threshold).astype(int)
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Licit", "Illicit"], yticklabels=["Licit", "Illicit"])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    # Hide empty subplots
    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved confusion matrices to {output_dir / 'confusion_matrices.png'}")


def plot_tsne_embeddings(results_dir: Path, output_dir: Path):
    """t-SNE scatter plots of learned embeddings, one per model."""
    npz_files = sorted(results_dir.glob("*_embeddings.npz"))
    if not npz_files:
        return

    n = len(npz_files)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    for idx, npz_path in enumerate(npz_files):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        data = np.load(npz_path)
        emb = data["embeddings"]
        labels = data["labels"]
        model_name = npz_path.stem.replace("_embeddings", "")

        # Subsample if too large
        max_points = 5000
        if len(emb) > max_points:
            rng = np.random.RandomState(42)
            idx_sub = rng.choice(len(emb), max_points, replace=False)
            emb = emb[idx_sub]
            labels = labels[idx_sub]

        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
        coords = tsne.fit_transform(emb)

        colors = np.where(labels == 1, "red", "blue")
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=3, alpha=0.5)
        ax.set_title(model_name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        # Legend
        ax.scatter([], [], c="blue", s=15, label="Licit (0)")
        ax.scatter([], [], c="red", s=15, label="Illicit (1)")
        ax.legend(fontsize=8, loc="upper right")

    for idx_empty in range(n, rows * cols):
        r, c = divmod(idx_empty, cols)
        axes[r, c].set_visible(False)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "tsne_embeddings.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved t-SNE embeddings to {output_dir / 'tsne_embeddings.png'}")


def plot_before_after_ap(results_root: Path, output_path: Path):
    """Grouped bar chart comparing baseline vs promoted AP on DGraphFin."""
    model_order = ["MLP", "Deep MLP", "GraphSAGE", "R-GCN", "TR-GNN"]
    model_keys = ["mlp", "deep_mlp", "graphsage", "rgcn", "trgnn"]
    seeds = [42, 123, 456]

    configs = {
        "Official": ("dgraphfin", "dgraphfin_promoted"),
        "Temporal": ("dgraphfin_temporal", "dgraphfin_temporal_promoted"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, (split_label, (base_dir, prom_dir)) in zip(axes, configs.items()):
        base_aps = []
        prom_aps = []
        for mk in model_keys:
            b_vals, p_vals = [], []
            for s in seeds:
                bp = results_root / base_dir / f"{mk}_seed{s}.json"
                pp = results_root / prom_dir / f"{mk}_seed{s}.json"
                if bp.exists():
                    with open(bp) as f:
                        b_vals.append(json.load(f)["test_metrics"]["ap"])
                if pp.exists():
                    with open(pp) as f:
                        p_vals.append(json.load(f)["test_metrics"]["ap"])
            base_aps.append(np.mean(b_vals) if b_vals else 0.0)
            prom_aps.append(np.mean(p_vals) if p_vals else 0.0)

        x = np.arange(len(model_order))
        width = 0.35
        ax.bar(x - width / 2, base_aps, width, label="Baseline", color="#78909c")
        ax.bar(x + width / 2, prom_aps, width, label="Promoted", color="#1e88e5")

        # Add delta annotations above promoted bars
        for i, (b, p) in enumerate(zip(base_aps, prom_aps)):
            delta = p - b
            if abs(delta) > 1e-6:
                ax.annotate(
                    f"+{delta:.4f}",
                    xy=(x[i] + width / 2, p),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="#1e88e5",
                    fontweight="bold",
                )

        ax.set_xlabel("Model")
        ax.set_ylabel("Mean AP (3 seeds)")
        ax.set_title(f"DGraphFin {split_label}")
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, rotation=30, ha="right")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("DGraphFin AP: Baseline vs Promoted Preset", fontsize=13, fontweight="bold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved before/after AP chart to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate result plots and tables")
    parser.add_argument("--results_dir", type=str, default="results", help="Root results directory")
    args = parser.parse_args()

    root = Path(args.results_dir)
    if not root.exists():
        logger.error(f"Results directory {root} does not exist")
        return

    # Process each subdirectory (one per experiment config)
    for subdir in sorted(root.iterdir()):
        if subdir.is_dir():
            logger.info(f"Processing {subdir.name}")
            results = load_results(subdir)
            if results:
                fig_dir = subdir / "figures"
                plot_training_curves(results, fig_dir)
                make_results_table(results, fig_dir)
                plot_metric_comparison(results, fig_dir)
                plot_roc_pr_curves(results, fig_dir)
                plot_ablation_deltas(results, fig_dir)
                plot_confusion_matrices(results, fig_dir)
                plot_tsne_embeddings(subdir, fig_dir)

    # Also process root level if there are JSON files there
    root_results = load_results(root)
    if root_results:
        fig_dir = root / "figures"
        plot_training_curves(root_results, fig_dir)
        make_results_table(root_results, fig_dir)
        plot_metric_comparison(root_results, fig_dir)
        plot_roc_pr_curves(root_results, fig_dir)
        plot_ablation_deltas(root_results, fig_dir)
        plot_confusion_matrices(root_results, fig_dir)
        plot_tsne_embeddings(root, fig_dir)


if __name__ == "__main__":
    main()
