# Temporal + Relational GNN for Fraud Detection

> Detailed reference. Run all shell commands from the repository root, not from this docs directory. [Back to README](../README.md).

Node classification under class imbalance with partial labels and temporal edges on **Elliptic++** and **DGraphFin**.

## Setup

Uses [uv](https://docs.astral.sh/uv/) for virtual environment and package management. Requires Python 3.10-3.12.

```bash
# Install uv if you do not have it
curl -LsSf https://astral.sh/uv/install.sh | sh  # macOS/Linux
# or: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows

# Create venv and install all dependencies
uv sync

# Install pyg-lib (required for NeighborLoader sampling in GNN models).
# The setup script tries a CUDA-matched wheel first (if applicable), then CPU.
# On macOS, it may warn and continue if no wheel exists for your torch version.
uv run python scripts/setup.py

# With Jupyter notebook support
uv sync --extra notebook
uv run python scripts/setup.py

# Test torch device backend (CUDA, MPS, or CPU)
python -c "import torch; device=('cuda' if torch.cuda.is_available() else 'mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'cpu'); print('torch',torch.__version__); print('built_with_cuda',torch.version.cuda); print('mps_available',hasattr(torch.backends,'mps') and torch.backends.mps.is_available()); print('selected_device',device)"
```

### Platform Support

Device is auto-detected at runtime.

| Platform | Accelerator | Notes |
|----------|-------------|-------|
| macOS (Apple Silicon) | MPS | Detected automatically |
| Windows / Linux (NVIDIA) | CUDA | Requires CUDA drivers installed |
| Any | CPU | Fallback |

You can also force a backend in training scripts:

```bash
uv run python scripts/run_baselines.py --config configs/elliptic_tx.yaml --device cuda
uv run python scripts/run_trgnn.py --config configs/elliptic_tx.yaml --device mps
uv run python scripts/run_all.py --device auto
```

## Data

### Automated Download

```bash
# Download all datasets
uv run python scripts/download_data.py

# Elliptic++ only
uv run python scripts/download_data.py --elliptic

# DGraphFin only
uv run python scripts/download_data.py --dgraphfin
```

### Elliptic++

Downloaded automatically from Google Drive via `gdown`. Files are placed under `data/elliptic/`.

| File | Description |
|------|-------------|
| `txs_features.csv` | 203,769 transactions, 182 features, 49 time steps |
| `txs_classes.csv` | Transaction labels: 1=illicit, 2=licit, 3=unknown |
| `txs_edgelist.csv` | 234,355 transaction-to-transaction edges |
| `wallets_features.csv` | 1,268,260 wallets, 55 features |
| `wallets_classes.csv` | Wallet labels: 1=illicit, 2=licit, 3=unknown |
| `AddrAddr_edgelist.csv` | 2,868,964 wallet-to-wallet edges |
| `AddrTx_edgelist.csv` | Address-to-transaction edges (hetero view) |
| `TxAddr_edgelist.csv` | Transaction-to-address edges (hetero view) |

Label distribution:
- tx view: 42,019 licit (90.2%), 4,545 illicit (9.8%), 157,205 unknown
- addr view: 338,871 licit (92.2%), 28,601 illicit (7.8%), 900,788 unknown

### DGraphFin

DGraphFin has no public direct download URL in this repo. The script supports two paths:

1. Kaggle (automatic): if `~/.kaggle/kaggle.json` exists, download from [Kaggle mirror](https://www.kaggle.com/datasets/gahoiambuj/dgraphfin).
2. Manual: download from [dgraph.xinye.com](https://dgraph.xinye.com) and extract to `data/dgraphfin/raw/`.

The dataset contains about 3.7M nodes, 4.3M edges, 17 node features, 11 edge types, and edge timestamps.

## Network Shape Analysis Plots

Generate report-ready network visualizations and structural metrics for each dataset:

```bash
uv run python scripts/network_analyses.py --data-root data --output-root network_analyises
```

Outputs are saved under `network_analyises/<dataset_name>/` (metrics JSON, centrality CSV, and figures), plus `network_analyises/summary.csv`.
The script also mirrors report-ready outputs into `docs/figures/` and `docs/references/network_analyises/` by default.

## Configuration-Driven Splits

Split behavior is controlled by each YAML config:

- `elliptic_tx`: temporal split with `splits.train_range`, `splits.val_range`, `splits.test_range`
- `elliptic_addr`: random split with `splits.train_ratio`, `splits.val_ratio`, `splits.type`
  - `random_stratified` keeps class proportions across train/val/test
  - any non-stratified type falls back to random labeled-node split
- `dgraphfin`: `splits.type` chooses `official` vs `temporal`
  - temporal split uses `splits.train_ratio` and `splits.val_ratio`

## Project Structure

```
graphtest/
|-- pyproject.toml
|-- configs/
|   |-- elliptic_tx.yaml
|   |-- elliptic_addr.yaml
|   |-- dgraphfin.yaml
|   `-- dgraphfin_temporal.yaml
|-- src/
|   |-- datasets/
|   |-- models/
|   |-- training/
|   `-- utils/
|-- scripts/
|   |-- download_data.py
|   |-- run_all.py
|   |-- run_baselines.py
|   |-- run_trgnn.py
|   |-- run_ablations.py
|   |-- network_analyses.py
|   |-- plot_results.py
|   `-- generate_diagrams.py
|-- docs/
|-- notebooks/
|-- data/      # gitignored
`-- results/   # gitignored
```

## Mermaid Diagrams

### 1) Code Architecture

```mermaid
flowchart TD
    C[configs/*.yaml] --> S1[scripts/run_baselines.py]
    C --> S2[scripts/run_trgnn.py]
    C --> S3[scripts/run_ablations.py]
    C --> S4[scripts/run_all.py]

    subgraph Core[src/]
        D[src/datasets/*]
        M[src/models/*]
        T[src/training/*]
        U[src/utils/*]
    end

    S1 --> D
    S1 --> M
    S1 --> T
    S2 --> D
    S2 --> M
    S2 --> T
    S3 --> D
    S3 --> M
    S3 --> T
    S4 --> D
    S4 --> M
    S4 --> T

    T --> U
    D --> U
    S4 --> P[scripts/plot_results.py]
    P --> R[(results/*.json + figures)]
```

### 2) Data Loading and Split Logic

```mermaid
flowchart LR
    A[Config file] --> B{dataset.name}
    B -->|elliptic_tx| TX[load_elliptic_tx]
    B -->|elliptic_addr| AD[load_elliptic_addr]
    B -->|dgraphfin| DG[load_dgraphfin]

    TX --> TXS[Temporal masks from train/val/test ranges]
    AD --> ADS[Random or random_stratified masks]
    DG --> DGS{splits.type}
    DGS -->|official| DGO[Use official masks]
    DGS -->|temporal| DGT[Temporal masks from train/val ratios]

    TXS --> G[GraphData]
    ADS --> G
    DGO --> G
    DGT --> G
```

### 3) Training and Evaluation Loop

```mermaid
flowchart TD
    A[GraphData + Model] --> B[Trainer init]
    B --> C[Compute train class weights]
    C --> D[Epoch loop]
    D --> E{uses_graph?}
    E -->|yes| F[NeighborLoader mini-batch train]
    E -->|no| G[Full-batch train]
    F --> H[Validation metrics]
    G --> H
    H --> I{Val AP improved?}
    I -->|yes| J[Save best state]
    I -->|no| K[Increase patience counter]
    J --> L{Stop condition}
    K --> L
    L -->|continue| D
    L -->|stop| M[Restore best model]
    M --> N[Tune threshold on val]
    N --> O[Test metrics + predictions]
    O --> P[Save JSON, checkpoint, embeddings]
```

### 4) End-to-End Experiment Pipeline

```mermaid
flowchart LR
    A[download_data.py] --> B[run_baselines.py]
    B --> C[run_trgnn.py]
    C --> D[run_ablations.py]
    D --> E[plot_results.py]
    E --> F[figures + markdown tables + logs]
```

### 5) Ablation Study Map

```mermaid
mindmap
  root((TR-GNN Ablations))
    Components
      no_time
      no_relation
      no_both
    Loss
      focal
      focal_no_time
      focal_no_relation
      focal_no_both
    Aggregation
      sum_aggr
    Depth
      depth_1
      depth_2
      depth_3
    Sampling
      fanout_small
      fanout_medium
      fanout_large
```

### 6) Model Capability Progression

```mermaid
flowchart LR
    A[MLP\nfeatures only] --> B[Deep MLP\nhigher capacity]
    B --> C[GraphSAGE\n+ graph structure]
    C --> D[R-GCN\n+ edge relation types]
    D --> E[TR-GNN\n+ edge time encoding]
```

## Models

| Model | Graph | Edge Type | Edge Time | Description |
|-------|:-----:|:---------:|:---------:|-------------|
| MLP | no | no | no | 2-layer MLP on node features |
| Deep MLP | no | no | no | wider/deeper feature-only baseline |
| GraphSAGE | yes | no | no | standard message passing |
| R-GCN | yes | yes | no | relational GCN with basis decomposition |
| TR-GNN | yes | yes | yes | temporal-relational GNN |

### TR-GNN Architecture

- relation embedding: `Embedding(num_relations, 32)`
- time embedding: `Embedding(num_time_steps, 32)` over bucketed timestamps
- message: `MLP([h_src || e_rel || e_time])`
- aggregation: `mean` by default (supports `sum` for ablation)
- update: residual + `LayerNorm`
- depth: typically 2-3 layers with neighbor sampling

## Running Experiments

### Full Pipeline

```bash
# full pipeline
uv run python scripts/run_all.py

# multi-seed
uv run python scripts/run_all.py --seeds 42 123 456

# skip data download
uv run python scripts/run_all.py --skip-download

# subset of configs
uv run python scripts/run_all.py --configs configs/elliptic_tx.yaml configs/dgraphfin.yaml

# single phase
uv run python scripts/run_all.py --only baselines
uv run python scripts/run_all.py --only trgnn
uv run python scripts/run_all.py --only ablations
uv run python scripts/run_all.py --only plots
```

### Individual Scripts

```bash
# baselines
uv run python scripts/run_baselines.py --config configs/elliptic_tx.yaml --seeds 42 123 456

# TR-GNN
uv run python scripts/run_trgnn.py --config configs/dgraphfin.yaml --seeds 42 123 456

# toggle TR-GNN components
uv run python scripts/run_trgnn.py --config configs/dgraphfin.yaml --use_time 0
uv run python scripts/run_trgnn.py --config configs/dgraphfin.yaml --use_relation 0

# ablations (default: all configured ablations)
uv run python scripts/run_ablations.py --config configs/elliptic_tx.yaml --seed 42

# selected ablations
uv run python scripts/run_ablations.py --config configs/elliptic_tx.yaml --seed 42 --ablations no_time no_relation focal sum_aggr

# regenerate plots/tables
uv run python scripts/plot_results.py --results_dir results/

# one-at-a-time intervention study (DGraphFin official + temporal)
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage all
uv run python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml
```

By default, study-specific plots are written to:
- `results/studies/dgraphfin_oat/plots`

You can override the plot output folder:

```bash
uv run python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml --plot-dir results/studies/dgraphfin_oat/plots
```

## OAT Study (DGraphFin)

This repository includes a reproducible one-at-a-time (OAT) study framework for TR-GNN improvements on:
- `configs/dgraphfin.yaml` (official split)
- `configs/dgraphfin_temporal.yaml` (temporal split)

Study manifest:
- `configs/studies/dgraphfin_oat.yaml`

Detailed design document:
- `docs/studies.md`

### Study Summary

The OAT study runs in four stages:
1. `baseline`: run baseline configs for screen and confirm seeds.
2. `screen`: run each intervention with seed `42` and promote candidates.
3. `confirm`: run promoted candidates on seeds `42,123,456` and apply keep/drop rules.
4. `cumulative`: greedily combine kept interventions and accept only incremental gains.

Primary decision metric:
- `AP` (tie-break: `Recall@100`)

Default decision thresholds (from manifest):
- screen promotion: `official AP delta >= -0.0005`
- keep in confirm:
  - `official mean AP delta >= +0.001`
  - `official seed wins >= 2/3`
  - `temporal mean AP delta >= -0.0005`
- cumulative accept:
  - `incremental official AP delta >= +0.0005`
  - `incremental temporal AP delta >= -0.0005`

### How To Run The Study

Run complete study (recommended):

```bash
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage all
uv run python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml
```

Run stage-by-stage:

```bash
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage baseline
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage screen
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage confirm
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage cumulative
uv run python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml
```

Resume behavior:
- runs are resumable by default (`execution.resume: true` in manifest)
- to force reruns, use `--no-resume`

```bash
uv run python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage confirm --no-resume
```

### Study Outputs

Main artifacts are written under:
- `results/studies/dgraphfin_oat/`

Key files:
- `runs.csv`: all executed runs and metrics
- `decisions.json`: promoted/kept interventions and deltas
- `cumulative_path.csv`: greedy cumulative acceptance path
- `plots/*.png`: study-specific plots (screen deltas, confirm deltas, cumulative progression)
- `artifacts/official/*.json` and `artifacts/temporal/*.json`: per-run result files
- `docs/studies/dgraphfin_oat_report.md`: generated markdown report

### Adopted Changes (Operationalized Preset)

Study decisions were frozen with:

```bash
uv run python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml
```

The final cumulative winner from `results/studies/dgraphfin_oat/decisions.json` is:
- `I09_reverse_edges_relid+I00_sum_aggr`

Promoted config presets:
- `configs/dgraphfin_promoted.yaml`
- `configs/dgraphfin_temporal_promoted.yaml`

Adopted changes in promoted presets:
- `dataset.add_reverse_edges: true`
- `model.aggr: sum`

Observed confirm-stage lift from study runs (`results/studies/dgraphfin_oat/runs.csv`):
- official AP: `0.0388 -> 0.0556` (`+0.0169`)
- temporal AP: `0.0292 -> 0.0442` (`+0.0151`)

Validation in the standard pipeline (completed):

```bash
uv run python scripts/run_all.py --configs configs/dgraphfin_promoted.yaml configs/dgraphfin_temporal_promoted.yaml --seeds 42 123 456 --skip-download
```

External 3-seed results (`results_initial/*` vs `results/dgraphfin*_promoted/*`):
- TR-GNN official AP: `0.0390 -> 0.0561` (`+0.0171`)
- TR-GNN temporal AP: `0.0293 -> 0.0440` (`+0.0147`)
- R-GCN official AP: `0.0401 -> 0.0529` (`+0.0128`)
- R-GCN temporal AP: `0.0308 -> 0.0436` (`+0.0128`)
- GraphSAGE official AP: `0.0379 -> 0.0427` (`+0.0048`)
- GraphSAGE temporal AP: `0.0312 -> 0.0345` (`+0.0033`)

Interpretation:
- promoted changes improve graph models (GraphSAGE/R-GCN/TR-GNN) and leave MLP/DeepMLP unchanged
- highest-leverage change was `I09_reverse_edges_relid`
- `I00_sum_aggr` added incremental gain after `I09`
- `I05_relative_time_encoding` and `I08_attn_trgnn_layer` helped independently but were not additive in the cumulative path

Repro commands outside study runner:

```bash
uv run python scripts/run_trgnn.py --config configs/dgraphfin_promoted.yaml --seeds 42 123 456
uv run python scripts/run_trgnn.py --config configs/dgraphfin_temporal_promoted.yaml --seeds 42 123 456
```

Optional pipeline-style run on promoted configs only:

```bash
uv run python scripts/run_all.py \
  --configs configs/dgraphfin_promoted.yaml configs/dgraphfin_temporal_promoted.yaml \
  --seeds 42 123 456 \
  --skip-download
```

To preserve prior outputs for comparison, keep a snapshot in:
- `results_initial/`

Detailed write-up and tables:
- `docs/final_report.md`
- `docs/studies/dgraphfin_oat_report.md`

## Ablations (TR-GNN)

Current ablation set includes:

- component toggles: `no_time`, `no_relation`, `no_both`
- focal-loss variants: `focal`, `focal_no_time`, `focal_no_relation`, `focal_no_both`
- aggregation variant: `sum_aggr`
- depth: `depth_1`, `depth_2`, `depth_3`
- fanout: `fanout_small`, `fanout_medium`, `fanout_large`

## Training Details

- loss: weighted cross-entropy (default), optional focal loss
- metrics: AUROC, AP, F1 (threshold tuned on val), Recall@100, Recall@1000
- mini-batch: `NeighborLoader` with fanout `[15, 10]`, batch size `1024`
- early stopping: validation AP, patience `20`
- labels: unknown (`y == -1`) excluded from loss/metrics, still used for message passing

## Reproducibility

- default seed: `42`
- recommended final reporting: mean +/- std over `42, 123, 456`
- scripts now reseed each model/ablation run so per-seed comparisons are not order-dependent
- fixed random sources: `random`, `numpy`, `torch`, `torch.cuda`, `PYTHONHASHSEED`, `cudnn.deterministic`

## Evaluation Note

Temporal-split runs are evaluated in a transductive setup (single full graph with split masks). Supervision and metrics are split-aware, but graph structure is shared for message passing.

## Developer Checks

```bash
# lint
uv run ruff check src scripts tests

# tests
uv run pytest -q
```
