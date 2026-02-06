"""Generate transposed markdown sample-data tables for each dataset view."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def sample_elliptic_tx(data_dir: Path, n: int = 3) -> str:
    """Transposed sample table for Elliptic++ TX view."""
    features_df = pd.read_csv(data_dir / "txs_features.csv", low_memory=False)
    classes_df = pd.read_csv(data_dir / "txs_classes.csv")
    id_to_label = dict(zip(classes_df.iloc[:, 0], classes_df.iloc[:, 1]))

    # Pick one licit, one illicit, one unknown
    labels = features_df.iloc[:, 0].map(id_to_label).fillna(3)
    sample_idx = []
    for cls in [1, 2, 3]:
        candidates = features_df.index[labels == cls].tolist()
        if candidates:
            sample_idx.append(candidates[0])
    # Pad if needed
    while len(sample_idx) < n:
        sample_idx.append(sample_idx[-1])

    rows = features_df.iloc[sample_idx]

    # Build field list: txId, Time step, first 5 local features, first 5 aggregate features, class
    col_names = list(features_df.columns)
    # Columns: txId (0), Time step (1), local features (2-94ish), aggregate features
    fields = [col_names[0], col_names[1]]
    # First 5 local features
    local_start = 2
    for i in range(local_start, min(local_start + 5, len(col_names))):
        fields.append(col_names[i])
    # First 5 aggregate features (start around column 96 typically, but we take from offset)
    agg_start = min(96, len(col_names))
    if agg_start < len(col_names):
        for i in range(agg_start, min(agg_start + 5, len(col_names))):
            fields.append(col_names[i])
    fields.append("class")

    # Build transposed table
    header = "| Field | " + " | ".join(f"Sample {i+1}" for i in range(len(sample_idx))) + " |"
    sep = "|" + "|".join(["---"] * (len(sample_idx) + 1)) + "|"
    lines = [header, sep]

    for field in fields:
        if field == "class":
            vals = [str(id_to_label.get(rows.iloc[j, 0], "unknown")) for j in range(len(sample_idx))]
            label_map = {"1": "illicit", "2": "licit", "3": "unknown", 1: "illicit", 2: "licit", 3: "unknown"}
            vals = [label_map.get(v, v) for v in vals]
        else:
            col_idx = col_names.index(field)
            vals = []
            for j in range(len(sample_idx)):
                v = rows.iloc[j, col_idx]
                if isinstance(v, float):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
        lines.append(f"| {field} | " + " | ".join(vals) + " |")

    return "\n".join(lines)


def sample_elliptic_addr(data_dir: Path, n: int = 3) -> str:
    """Transposed sample table for Elliptic++ Address view."""
    features_df = pd.read_csv(data_dir / "wallets_features.csv", low_memory=False)
    classes_df = pd.read_csv(data_dir / "wallets_classes.csv")
    id_to_label = dict(zip(classes_df.iloc[:, 0], classes_df.iloc[:, 1]))

    labels = features_df.iloc[:, 0].map(id_to_label).fillna(3)
    sample_idx = []
    for cls in [1, 2, 3]:
        candidates = features_df.index[labels == cls].tolist()
        if candidates:
            sample_idx.append(candidates[0])
    while len(sample_idx) < n:
        sample_idx.append(sample_idx[-1])

    rows = features_df.iloc[sample_idx]
    col_names = list(features_df.columns)

    # Use all columns + class
    fields = col_names[:] + ["class"]

    header = "| Field | " + " | ".join(f"Sample {i+1}" for i in range(len(sample_idx))) + " |"
    sep = "|" + "|".join(["---"] * (len(sample_idx) + 1)) + "|"
    lines = [header, sep]

    for field in fields:
        if field == "class":
            vals = []
            for j in range(len(sample_idx)):
                v = id_to_label.get(rows.iloc[j, 0], 3)
                label_map = {1: "illicit", 2: "licit", 3: "unknown", "1": "illicit", "2": "licit", "3": "unknown"}
                vals.append(label_map.get(v, str(v)))
        else:
            col_idx = col_names.index(field)
            vals = []
            for j in range(len(sample_idx)):
                v = rows.iloc[j, col_idx]
                if isinstance(v, float):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
        lines.append(f"| {field} | " + " | ".join(vals) + " |")

    return "\n".join(lines)


def sample_dgraphfin(data_dir: Path, n: int = 3) -> str:
    """Transposed sample table for DGraphFin."""
    npz_candidates = list(Path(data_dir).rglob("*.npz"))
    if not npz_candidates:
        return "*DGraphFin data not found.*"

    data = np.load(npz_candidates[0])
    x = data["x"]
    y = data["y"]

    # Pick one normal (0), one fraud (1), one background (2 or 3)
    sample_idx = []
    for cls in [0, 1, 2]:
        candidates = np.where(y == cls)[0]
        if len(candidates) > 0:
            sample_idx.append(int(candidates[0]))
    while len(sample_idx) < n:
        sample_idx.append(sample_idx[-1])

    label_map = {0: "normal (0)", 1: "fraud (1)", 2: "background (2)", 3: "background (3)"}

    fields = ["node_id"] + [f"Feature_{i}" for i in range(x.shape[1])] + ["label"]

    header = "| Field | " + " | ".join(f"Sample {i+1}" for i in range(len(sample_idx))) + " |"
    sep = "|" + "|".join(["---"] * (len(sample_idx) + 1)) + "|"
    lines = [header, sep]

    for field in fields:
        if field == "node_id":
            vals = [str(idx) for idx in sample_idx]
        elif field == "label":
            vals = [label_map.get(int(y[idx]), str(y[idx])) for idx in sample_idx]
        else:
            feat_idx = int(field.split("_")[1])
            vals = [f"{x[idx, feat_idx]:.4f}" for idx in sample_idx]
        lines.append(f"| {field} | " + " | ".join(vals) + " |")

    return "\n".join(lines)


def main():
    elliptic_dir = Path("data/elliptic")
    dgraphfin_dir = Path("data/dgraphfin")

    print("# Appendix A: Sample Dataset Records\n")

    if elliptic_dir.exists():
        tx_features = elliptic_dir / "txs_features.csv"
        if tx_features.exists():
            print("## Elliptic++ TX View (3 sample transactions)\n")
            print(sample_elliptic_tx(elliptic_dir))
            print()

        addr_features = elliptic_dir / "wallets_features.csv"
        if addr_features.exists():
            print("## Elliptic++ Address View (3 sample wallets)\n")
            print(sample_elliptic_addr(elliptic_dir))
            print()
    else:
        print("*Elliptic++ data directory not found at data/elliptic.*\n")

    if dgraphfin_dir.exists():
        print("## DGraphFin (3 sample nodes)\n")
        print(sample_dgraphfin(dgraphfin_dir))
        print()
    else:
        print("*DGraphFin data directory not found at data/dgraphfin.*\n")


if __name__ == "__main__":
    main()
