"""Create publication-ready network plots and structural metrics per dataset.

Outputs are written under `network_analyises/` by default:
  - metrics.json
  - centrality_rankings.csv
  - network_snapshot.png
  - degree_profile.png
  - component_sizes.png
  - overview_card.png

The script is intentionally self-contained (does not rely on project loaders)
so it can be run independently for report figure iteration.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

logger = logging.getLogger(__name__)


@dataclass
class NetworkDataset:
    name: str
    num_nodes: int
    src: np.ndarray
    dst: np.ndarray
    labels: np.ndarray | None
    directed: bool = True


def configure_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 240,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "grid.alpha": 0.25,
        }
    )


def _read_indexed_labels(
    classes_path: Path,
    node_ids: np.ndarray,
    mapping: dict[Any, int],
) -> np.ndarray:
    classes_df = pd.read_csv(classes_path)
    key_col = classes_df.columns[0]
    val_col = classes_df.columns[1]
    # Some source files can contain duplicate IDs. Keep first occurrence so the
    # index used for mapping is unique and stable.
    dup_count = int(classes_df.duplicated(subset=[key_col]).sum())
    if dup_count > 0:
        logger.warning(
            "Label file %s has %d duplicate IDs in column %s; keeping first occurrence.",
            classes_path,
            dup_count,
            key_col,
        )
    lookup = classes_df[[key_col, val_col]].drop_duplicates(subset=[key_col], keep="first").set_index(key_col)[val_col]
    labels = pd.Series(node_ids).map(lookup).map(mapping).fillna(-1).astype(np.int8)
    return labels.to_numpy()


def _edges_with_index_map(
    edges_path: Path,
    node_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    node_index = pd.Index(node_ids)
    if node_index.has_duplicates:
        dup_count = int(node_index.duplicated().sum())
        logger.warning(
            "Node ID list for %s has %d duplicates; deduplicating before edge mapping.",
            edges_path,
            dup_count,
        )
        node_index = node_index.drop_duplicates(keep="first")
    id_to_idx = pd.Series(np.arange(node_index.size, dtype=np.int64), index=node_index)
    edges_df = pd.read_csv(edges_path, usecols=[0, 1])

    src_idx = edges_df.iloc[:, 0].map(id_to_idx)
    dst_idx = edges_df.iloc[:, 1].map(id_to_idx)
    valid = src_idx.notna() & dst_idx.notna()

    src = src_idx[valid].astype(np.int64).to_numpy()
    dst = dst_idx[valid].astype(np.int64).to_numpy()
    return src, dst


def load_elliptic_tx(data_root: Path) -> NetworkDataset | None:
    base = data_root / "elliptic"
    tx_features = base / "txs_features.csv"
    tx_edges = base / "txs_edgelist.csv"
    tx_classes = base / "txs_classes.csv"

    if not (tx_features.exists() and tx_edges.exists() and tx_classes.exists()):
        logger.warning("Skipping elliptic_tx: required files not found under %s", base)
        return None

    tx_ids = pd.read_csv(tx_features, usecols=[0]).iloc[:, 0].to_numpy()
    labels = _read_indexed_labels(
        tx_classes,
        tx_ids,
        mapping={1: 1, 2: 0, 3: -1, "1": 1, "2": 0, "3": -1},
    )
    src, dst = _edges_with_index_map(tx_edges, tx_ids)

    return NetworkDataset(
        name="elliptic_tx",
        num_nodes=int(tx_ids.size),
        src=src,
        dst=dst,
        labels=labels,
        directed=True,
    )


def load_elliptic_addr(data_root: Path) -> NetworkDataset | None:
    base = data_root / "elliptic"
    wallet_features = base / "wallets_features.csv"
    wallet_edges = base / "AddrAddr_edgelist.csv"
    wallet_classes = base / "wallets_classes.csv"

    if not (wallet_features.exists() and wallet_edges.exists() and wallet_classes.exists()):
        logger.warning("Skipping elliptic_addr: required files not found under %s", base)
        return None

    wallet_ids = pd.read_csv(wallet_features, usecols=[0]).iloc[:, 0].to_numpy()
    wallet_index = pd.Index(wallet_ids)
    if wallet_index.has_duplicates:
        dup_count = int(wallet_index.duplicated().sum())
        logger.info(
            "elliptic_addr has %d duplicate wallet IDs in wallets_features.csv; "
            "using unique wallet IDs for graph nodes.",
            dup_count,
        )
        wallet_ids = wallet_index.drop_duplicates(keep="first").to_numpy()

    labels = _read_indexed_labels(
        wallet_classes,
        wallet_ids,
        mapping={1: 1, 2: 0, 3: -1, "1": 1, "2": 0, "3": -1},
    )
    src, dst = _edges_with_index_map(wallet_edges, wallet_ids)

    return NetworkDataset(
        name="elliptic_addr",
        num_nodes=int(wallet_ids.size),
        src=src,
        dst=dst,
        labels=labels,
        directed=True,
    )


def load_dgraphfin(data_root: Path) -> NetworkDataset | None:
    base = data_root / "dgraphfin"
    npz_files = sorted(base.rglob("*.npz"))
    if not npz_files:
        logger.warning("Skipping dgraphfin: no .npz found under %s", base)
        return None

    data = np.load(npz_files[0], allow_pickle=False)
    raw_ei = np.asarray(data["edge_index"])
    if raw_ei.ndim != 2:
        raise ValueError("Unexpected dgraphfin edge_index shape")

    if raw_ei.shape[0] == 2:
        src = raw_ei[0].astype(np.int64, copy=False)
        dst = raw_ei[1].astype(np.int64, copy=False)
    elif raw_ei.shape[1] == 2:
        src = raw_ei[:, 0].astype(np.int64, copy=False)
        dst = raw_ei[:, 1].astype(np.int64, copy=False)
    else:
        raise ValueError("Unexpected dgraphfin edge_index layout")

    if "x" in data:
        num_nodes = int(np.asarray(data["x"]).shape[0])
    else:
        num_nodes = int(max(src.max(initial=0), dst.max(initial=0)) + 1)

    labels = None
    if "y" in data:
        raw_y = np.asarray(data["y"]).reshape(-1)
        if raw_y.size == num_nodes:
            labels = np.full(num_nodes, -1, dtype=np.int8)
            labels[raw_y == 0] = 0
            labels[raw_y == 1] = 1

    return NetworkDataset(
        name="dgraphfin",
        num_nodes=num_nodes,
        src=src,
        dst=dst,
        labels=labels,
        directed=True,
    )


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    arr = np.sort(arr)
    total = arr.sum()
    if total <= 0:
        return 0.0
    n = arr.size
    weighted = np.sum((2 * np.arange(1, n + 1) - n - 1) * arr)
    return float(weighted / (n * total))


def power_law_tail_fit(degrees: np.ndarray) -> tuple[float | None, float | None]:
    deg = degrees[degrees > 0]
    if deg.size < 50:
        return None, None

    cutoff = np.quantile(deg, 0.70)
    tail = np.sort(deg[deg >= cutoff])
    if tail.size < 25:
        return None, None

    ccdf = 1.0 - np.arange(1, tail.size + 1) / tail.size
    valid = ccdf > 0
    x = np.log10(tail[valid].astype(np.float64))
    y = np.log10(ccdf[valid])
    if x.size < 10:
        return None, None

    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(r2)


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        if np.isnan(value):
            return None
        return float(value)
    except Exception:
        return None


def compute_component_stats(
    num_nodes: int,
    src: np.ndarray,
    dst: np.ndarray,
    exact_threshold_nodes: int = 300_000,
    exact_threshold_edges: int = 2_500_000,
) -> dict[str, Any]:
    num_edges = int(src.size)
    can_compute_exact = num_nodes <= exact_threshold_nodes and num_edges <= exact_threshold_edges

    if not can_compute_exact:
        return {
            "method": "skipped_exact",
            "num_components": None,
            "giant_component_fraction": None,
            "top_component_sizes": [],
        }

    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    data = np.ones(rows.size, dtype=np.uint8)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))

    n_comp, labels = connected_components(adj, directed=False, return_labels=True)
    sizes = np.bincount(labels)
    sizes_sorted = np.sort(sizes)[::-1]

    return {
        "method": "exact",
        "num_components": int(n_comp),
        "giant_component_fraction": float(sizes_sorted[0] / num_nodes) if num_nodes > 0 else 0.0,
        "top_component_sizes": [int(x) for x in sizes_sorted[:20]],
    }


def sample_graph_for_visuals(
    dataset: NetworkDataset,
    max_nodes: int,
    max_edges: int,
    seed: int,
) -> tuple[nx.Graph, dict[int, int]]:
    rng = np.random.default_rng(seed)
    num_nodes = dataset.num_nodes
    src, dst = dataset.src, dataset.dst
    degrees = np.bincount(np.concatenate([src, dst]), minlength=num_nodes)

    if num_nodes <= max_nodes:
        chosen = np.arange(num_nodes, dtype=np.int64)
    else:
        n_hubs = max(128, int(max_nodes * 0.30))
        n_hubs = min(n_hubs, max_nodes)
        hub_idx = np.argpartition(degrees, -n_hubs)[-n_hubs:]

        remaining = np.setdiff1d(np.arange(num_nodes, dtype=np.int64), hub_idx, assume_unique=False)
        n_random = max_nodes - hub_idx.size
        if n_random > 0 and remaining.size > 0:
            rand_idx = rng.choice(remaining, size=min(n_random, remaining.size), replace=False)
            chosen = np.unique(np.concatenate([hub_idx, rand_idx]))
        else:
            chosen = np.unique(hub_idx)

    node_mask = np.zeros(num_nodes, dtype=bool)
    node_mask[chosen] = True

    keep = node_mask[src] & node_mask[dst]
    s = src[keep]
    d = dst[keep]

    if s.size > max_edges:
        pick = rng.choice(s.size, size=max_edges, replace=False)
        s = s[pick]
        d = d[pick]

    local_id = np.full(num_nodes, -1, dtype=np.int64)
    local_id[chosen] = np.arange(chosen.size, dtype=np.int64)
    s_local = local_id[s]
    d_local = local_id[d]

    valid = (s_local >= 0) & (d_local >= 0) & (s_local != d_local)
    s_local = s_local[valid]
    d_local = d_local[valid]

    graph = nx.Graph()
    graph.add_nodes_from(range(chosen.size))
    if s_local.size:
        graph.add_edges_from(np.column_stack([s_local, d_local]).tolist())

    isolates = list(nx.isolates(graph))
    if isolates:
        graph.remove_nodes_from(isolates)

    local_to_original = {int(local): int(chosen[local]) for local in graph.nodes()}
    return graph, local_to_original


def _top_rank(metric: dict[int, float], local_to_original: dict[int, int], k: int = 10) -> list[dict[str, Any]]:
    rows = []
    for node, score in sorted(metric.items(), key=lambda item: item[1], reverse=True)[:k]:
        rows.append(
            {
                "local_node": int(node),
                "node_id": int(local_to_original.get(int(node), -1)),
                "score": float(score),
            }
        )
    return rows


def compute_sample_metrics(
    graph: nx.Graph,
    local_to_original: dict[int, int],
    seed: int,
) -> dict[str, Any]:
    if graph.number_of_nodes() == 0:
        return {
            "sample_nodes": 0,
            "sample_edges": 0,
            "avg_clustering": None,
            "transitivity": None,
            "assortativity": None,
            "max_core_number": None,
            "top_degree_centrality": [],
            "top_betweenness": [],
            "top_pagerank": [],
        }

    degree_c = nx.degree_centrality(graph)
    pagerank = nx.pagerank(graph, alpha=0.85)

    k = min(256, max(8, graph.number_of_nodes() // 8))
    if graph.number_of_nodes() > 2:
        betweenness = nx.betweenness_centrality(graph, k=k, seed=seed, normalized=True)
    else:
        betweenness = {n: 0.0 for n in graph.nodes()}

    try:
        assort = nx.degree_assortativity_coefficient(graph)
    except Exception:
        assort = None

    try:
        core_num = nx.core_number(graph)
        max_core = max(core_num.values()) if core_num else None
    except Exception:
        max_core = None

    comp_sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)

    return {
        "sample_nodes": int(graph.number_of_nodes()),
        "sample_edges": int(graph.number_of_edges()),
        "avg_clustering": _safe_float(nx.average_clustering(graph)),
        "transitivity": _safe_float(nx.transitivity(graph)),
        "assortativity": _safe_float(assort),
        "max_core_number": int(max_core) if max_core is not None else None,
        "sample_component_sizes": [int(x) for x in comp_sizes[:20]],
        "top_degree_centrality": _top_rank(degree_c, local_to_original, k=12),
        "top_betweenness": _top_rank(betweenness, local_to_original, k=12),
        "top_pagerank": _top_rank(pagerank, local_to_original, k=12),
    }


def compute_global_metrics(dataset: NetworkDataset) -> tuple[dict[str, Any], np.ndarray]:
    n = dataset.num_nodes
    m = int(dataset.src.size)

    out_deg = np.bincount(dataset.src, minlength=n)
    in_deg = np.bincount(dataset.dst, minlength=n)
    degree = out_deg + in_deg

    density = float(m / (n * (n - 1))) if n > 1 else 0.0
    slope, r2 = power_law_tail_fit(degree)

    components = compute_component_stats(n, dataset.src, dataset.dst)

    metrics = {
        "dataset": dataset.name,
        "directed": dataset.directed,
        "num_nodes": int(n),
        "num_edges": int(m),
        "edge_to_node_ratio": float(m / n) if n > 0 else 0.0,
        "density_directed": density,
        "avg_total_degree": float(np.mean(degree)) if n > 0 else 0.0,
        "median_total_degree": float(np.median(degree)) if n > 0 else 0.0,
        "p90_degree": float(np.percentile(degree, 90)) if n > 0 else 0.0,
        "p99_degree": float(np.percentile(degree, 99)) if n > 0 else 0.0,
        "max_degree": int(np.max(degree)) if n > 0 else 0,
        "zero_degree_fraction": float(np.mean(degree == 0)) if n > 0 else 0.0,
        "degree_gini": gini_coefficient(degree),
        "powerlaw_tail_slope": slope,
        "powerlaw_tail_r2": r2,
        **components,
    }

    if dataset.labels is not None and dataset.labels.size == n:
        labels = dataset.labels
        known = labels >= 0
        fraud = labels == 1
        licit = labels == 0
        metrics["label_stats"] = {
            "known_labels": int(known.sum()),
            "unknown_labels": int((labels < 0).sum()),
            "fraud_labels": int(fraud.sum()),
            "licit_labels": int(licit.sum()),
            "fraud_rate_known": float(fraud.sum() / max(known.sum(), 1)),
        }

    return metrics, degree


def plot_network_snapshot(
    dataset_name: str,
    graph: nx.Graph,
    local_to_original: dict[int, int],
    degree_global: np.ndarray,
    labels: np.ndarray | None,
    output_path: Path,
    seed: int,
) -> None:
    if graph.number_of_nodes() == 0:
        return

    pos = nx.spring_layout(graph, seed=seed, k=1.8 / np.sqrt(max(graph.number_of_nodes(), 1)), iterations=250)
    nodes = list(graph.nodes())
    orig_nodes = np.array([local_to_original[n] for n in nodes], dtype=np.int64)
    node_deg = degree_global[orig_nodes]
    size_scale = np.log1p(node_deg + 1.0)
    size_scale = 18 + 165 * (size_scale / max(size_scale.max(), 1e-6))

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_facecolor("#f8fbff")

    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        width=0.45,
        alpha=0.12,
        edge_color="#3d4f67",
    )

    if labels is not None and labels.size > orig_nodes.max(initial=-1):
        palette = {-1: "#a0a8b8", 0: "#1f9e89", 1: "#d04a02"}
        label_vals = labels[orig_nodes]
        colors = [palette.get(int(v), "#7f8c9c") for v in label_vals]
        nx.draw_networkx_nodes(graph, pos, nodelist=nodes, node_color=colors, node_size=size_scale, ax=ax, linewidths=0.0)

        legend_items = [
            Patch(facecolor="#d04a02", edgecolor="none", label="Fraud"),
            Patch(facecolor="#1f9e89", edgecolor="none", label="Licit"),
            Patch(facecolor="#a0a8b8", edgecolor="none", label="Unknown"),
        ]
        ax.legend(handles=legend_items, loc="upper right", title="Node label")
    else:
        color_scale = np.log1p(node_deg)
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodes,
            node_color=color_scale,
            cmap="viridis",
            node_size=size_scale,
            ax=ax,
            linewidths=0.0,
        )

    ax.set_title(f"{dataset_name}: sampled network snapshot")
    ax.text(
        0.01,
        0.01,
        f"Sampled nodes: {graph.number_of_nodes():,} | edges: {graph.number_of_edges():,}",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#b8c0cc", "alpha": 0.9},
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_degree_profile(
    dataset_name: str,
    degree: np.ndarray,
    slope: float | None,
    r2: float | None,
    output_path: Path,
) -> None:
    positive = degree[degree > 0]
    if positive.size == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    bins = np.logspace(np.log10(max(1, positive.min())), np.log10(max(2, positive.max())), 42)

    axes[0].hist(positive, bins=bins, color="#0b84a5", alpha=0.85, edgecolor="white")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Degree (log)")
    axes[0].set_ylabel("Node count (log)")
    axes[0].set_title("Degree histogram")

    sorted_deg = np.sort(positive)
    ccdf = 1.0 - np.arange(1, sorted_deg.size + 1) / sorted_deg.size
    axes[1].plot(sorted_deg, ccdf, color="#f25757", linewidth=2.0)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Degree (log)")
    axes[1].set_ylabel("P(Degree >= k) (log)")
    axes[1].set_title("Degree CCDF")

    if slope is not None and r2 is not None:
        axes[1].text(
            0.04,
            0.08,
            f"Tail slope: {slope:.2f}\nR^2: {r2:.2f}",
            transform=axes[1].transAxes,
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#c9c9c9", "alpha": 0.9},
        )

    fig.suptitle(f"{dataset_name}: degree distribution profile", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_component_sizes(
    dataset_name: str,
    component_sizes: list[int],
    method: str,
    output_path: Path,
) -> None:
    if not component_sizes:
        return

    top = component_sizes[:20]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(np.arange(1, len(top) + 1), top, color="#6c8ebf")
    ax.set_yscale("log")
    ax.set_xlabel("Connected component rank")
    ax.set_ylabel("Component size (log)")
    label = "exact" if method == "exact" else "sample-based"
    ax.set_title(f"{dataset_name}: top component sizes ({label})")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_overview_card(
    dataset_name: str,
    global_metrics: dict[str, Any],
    sample_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0])
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_txt = fig.add_subplot(gs[0, 1])

    top_degree = sample_metrics.get("top_degree_centrality", [])[:10]
    if top_degree:
        labels = [str(row["node_id"]) for row in top_degree][::-1]
        scores = [row["score"] for row in top_degree][::-1]
        y = np.arange(len(labels))
        ax_bar.barh(y, scores, color="#2a9d8f")
        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(labels)
        ax_bar.set_xlabel("Degree centrality")
        ax_bar.set_title("Top sampled nodes by degree centrality")
    else:
        ax_bar.text(0.5, 0.5, "No sampled centrality rankings", ha="center", va="center")
        ax_bar.set_axis_off()

    stats_lines = [
        f"Nodes: {global_metrics['num_nodes']:,}",
        f"Edges: {global_metrics['num_edges']:,}",
        f"Density (directed): {global_metrics['density_directed']:.3e}",
        f"Avg degree: {global_metrics['avg_total_degree']:.2f}",
        f"Degree Gini: {global_metrics['degree_gini']:.3f}",
        f"Zero-degree fraction: {global_metrics['zero_degree_fraction']:.3f}",
        f"P99 degree: {global_metrics['p99_degree']:.1f}",
    ]
    if global_metrics.get("num_components") is not None:
        stats_lines.append(f"Components: {global_metrics['num_components']:,}")
    if global_metrics.get("giant_component_fraction") is not None:
        stats_lines.append(f"Giant component frac: {global_metrics['giant_component_fraction']:.3f}")
    if global_metrics.get("powerlaw_tail_slope") is not None:
        stats_lines.append(f"Tail slope: {global_metrics['powerlaw_tail_slope']:.2f}")
    if "label_stats" in global_metrics:
        ls = global_metrics["label_stats"]
        stats_lines.append(f"Fraud rate (known): {ls['fraud_rate_known']:.3f}")

    ax_txt.axis("off")
    ax_txt.text(
        0.01,
        0.98,
        "\n".join(stats_lines),
        va="top",
        ha="left",
        fontsize=11,
        linespacing=1.5,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f7f7f7", "edgecolor": "#d0d0d0"},
    )
    ax_txt.set_title("Structural summary")

    fig.suptitle(f"{dataset_name}: network analysis overview", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_rankings_csv(sample_metrics: dict[str, Any], path: Path) -> None:
    rows = []
    for metric_name in ("top_degree_centrality", "top_betweenness", "top_pagerank"):
        for rank, item in enumerate(sample_metrics.get(metric_name, []), start=1):
            rows.append(
                {
                    "metric": metric_name.replace("top_", ""),
                    "rank": rank,
                    "node_id": item["node_id"],
                    "local_node": item["local_node"],
                    "score": item["score"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def analyze_one_dataset(
    dataset: NetworkDataset,
    output_root: Path,
    seed: int,
    max_layout_nodes: int,
    max_layout_edges: int,
) -> dict[str, Any]:
    output_dir = output_root / dataset.name
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[%s] Computing global metrics", dataset.name)
    global_metrics, degree = compute_global_metrics(dataset)

    logger.info("[%s] Building sampled graph for visuals", dataset.name)
    sampled_graph, local_to_original = sample_graph_for_visuals(
        dataset,
        max_nodes=max_layout_nodes,
        max_edges=max_layout_edges,
        seed=seed,
    )
    sample_metrics = compute_sample_metrics(sampled_graph, local_to_original, seed=seed)
    global_metrics["sample_metrics"] = sample_metrics

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(global_metrics, f, indent=2, default=_json_default)

    save_rankings_csv(sample_metrics, output_dir / "centrality_rankings.csv")

    plot_network_snapshot(
        dataset_name=dataset.name,
        graph=sampled_graph,
        local_to_original=local_to_original,
        degree_global=degree,
        labels=dataset.labels,
        output_path=output_dir / "network_snapshot.png",
        seed=seed,
    )
    plot_degree_profile(
        dataset_name=dataset.name,
        degree=degree,
        slope=global_metrics.get("powerlaw_tail_slope"),
        r2=global_metrics.get("powerlaw_tail_r2"),
        output_path=output_dir / "degree_profile.png",
    )

    component_sizes = global_metrics.get("top_component_sizes", [])
    if not component_sizes:
        component_sizes = sample_metrics.get("sample_component_sizes", [])
    plot_component_sizes(
        dataset_name=dataset.name,
        component_sizes=component_sizes,
        method=str(global_metrics.get("method")),
        output_path=output_dir / "component_sizes.png",
    )

    plot_overview_card(
        dataset_name=dataset.name,
        global_metrics=global_metrics,
        sample_metrics=sample_metrics,
        output_path=output_dir / "overview_card.png",
    )

    logger.info("[%s] Saved analysis artifacts to %s", dataset.name, output_dir)
    return {
        "dataset": dataset.name,
        "nodes": global_metrics["num_nodes"],
        "edges": global_metrics["num_edges"],
        "density_directed": global_metrics["density_directed"],
        "avg_degree": global_metrics["avg_total_degree"],
        "degree_gini": global_metrics["degree_gini"],
        "components_method": global_metrics.get("method"),
        "num_components": global_metrics.get("num_components"),
        "giant_component_fraction": global_metrics.get("giant_component_fraction"),
    }


def copy_results_to_report_assets(
    output_root: Path,
    report_fig_dir: Path,
    report_ref_dir: Path,
) -> None:
    """Mirror generated artifacts into report folders.

    - Figures go to docs/figures with stable prefixed names.
    - Structured data (JSON/CSV) goes to docs/references/network_analyises.
    """
    report_fig_dir.mkdir(parents=True, exist_ok=True)
    report_ref_dir.mkdir(parents=True, exist_ok=True)

    for dataset_dir in sorted(output_root.iterdir()):
        if not dataset_dir.is_dir():
            continue

        dataset_name = dataset_dir.name

        # Copy plot images for direct use from docs/final_report.md.
        for png in sorted(dataset_dir.glob("*.png")):
            target = report_fig_dir / f"network_{dataset_name}_{png.name}"
            shutil.copy2(png, target)

        # Copy metrics/csv references for reproducibility appendix material.
        for artifact in sorted(dataset_dir.glob("*.json")) + sorted(dataset_dir.glob("*.csv")):
            target = report_ref_dir / f"{dataset_name}_{artifact.name}"
            shutil.copy2(artifact, target)

    summary_csv = output_root / "summary.csv"
    if summary_csv.exists():
        shutil.copy2(summary_csv, report_ref_dir / "summary.csv")

    logger.info(
        "Copied report assets to figures=%s and references=%s",
        report_fig_dir,
        report_ref_dir,
    )


def build_datasets(data_root: Path, names: list[str]) -> list[NetworkDataset]:
    loaders = {
        "elliptic_tx": load_elliptic_tx,
        "elliptic_addr": load_elliptic_addr,
        "dgraphfin": load_dgraphfin,
    }
    datasets = []
    for name in names:
        ds = loaders[name](data_root)
        if ds is not None:
            datasets.append(ds)
    return datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dataset network plots and structural metrics for the report."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Root directory containing elliptic/ and dgraphfin/ data folders.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="network_analyises",
        help="Output directory for metrics and figures.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=["elliptic_tx", "elliptic_addr", "dgraphfin"],
        choices=["elliptic_tx", "elliptic_addr", "dgraphfin"],
        help="Datasets to analyze.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling/layout.")
    parser.add_argument(
        "--max-layout-nodes",
        type=int,
        default=2200,
        help="Maximum sampled nodes used for network snapshot visuals.",
    )
    parser.add_argument(
        "--max-layout-edges",
        type=int,
        default=12000,
        help="Maximum sampled edges used for network snapshot visuals.",
    )
    parser.add_argument(
        "--report-fig-dir",
        type=str,
        default="docs/figures",
        help="Directory where report-ready figures are mirrored.",
    )
    parser.add_argument(
        "--report-ref-dir",
        type=str,
        default="docs/references/network_analyises",
        help="Directory where report reference metrics/csv files are mirrored.",
    )
    parser.add_argument(
        "--skip-report-copy",
        action="store_true",
        help="Do not mirror outputs to report figure/reference folders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configure_plot_style()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    datasets = build_datasets(data_root=data_root, names=args.datasets)
    if not datasets:
        logger.warning(
            "No datasets loaded. Ensure data is available under %s "
            "(expected: elliptic/ and dgraphfin/).",
            data_root,
        )
        return

    summary_rows = []
    for ds in datasets:
        summary = analyze_one_dataset(
            dataset=ds,
            output_root=output_root,
            seed=args.seed,
            max_layout_nodes=args.max_layout_nodes,
            max_layout_edges=args.max_layout_edges,
        )
        summary_rows.append(summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_root / "summary.csv", index=False)
    logger.info("Saved summary to %s", output_root / "summary.csv")

    if not args.skip_report_copy:
        copy_results_to_report_assets(
            output_root=output_root,
            report_fig_dir=Path(args.report_fig_dir),
            report_ref_dir=Path(args.report_ref_dir),
        )


if __name__ == "__main__":
    main()
