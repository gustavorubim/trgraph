# Temporal + Relational GNN for Fraud Detection

Research on node-level fraud detection in temporal, heterogeneous financial graphs under severe class imbalance and partial labels. The project compares graph architectures on Elliptic++ and DGraphFin and studies the effect of graph construction and model design.

[Research report](docs/final_report.md) · [Short report](docs/final_report_short.md) · [Experiment guide](docs/experiment-guide.md) · [Contributing](CONTRIBUTING.md)

## Study results

The checked-in experiment guide records three-seed external results before/after the promoted reverse-edge and sum-aggregation presets on DGraphFin:

| Model | Official AP | Temporal AP |
| --- | ---: | ---: |
| TR-GNN | 0.0390 → 0.0561 | 0.0293 → 0.0440 |
| R-GCN | 0.0401 → 0.0529 | 0.0308 → 0.0436 |
| GraphSAGE | 0.0379 → 0.0427 | 0.0312 → 0.0345 |

![DGraphFin before and after average precision](docs/figures/dgraphfin_before_after_ap.png)

These are previously reported research results, not a fresh replication. Temporal-split runs use a transductive full graph with split-aware supervision and metrics; the full structure is shared for message passing. Read the [report](docs/final_report.md) for design, interpretation and caveats.

## Quick start

Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/) are required. Run from the repository root:

```bash
git clone https://github.com/gustavorubim/trgraph.git
cd trgraph
uv sync
uv run python scripts/setup.py
uv run pytest -q
```

The setup script installs a compatible PyG sampling wheel when available. Full experiments download and process large external datasets; begin with the developer checks. See the [experiment guide](docs/experiment-guide.md#running-experiments) for reproduction commands, presets, seeds, and hardware setup.

## Data

- Elliptic++: Bitcoin transaction/address graph benchmark.
- [DGraphFin](https://dgraph.xinye.com): temporal financial network benchmark ([Kaggle mirror](https://www.kaggle.com/datasets/gahoiambuj/dgraphfin)).

Datasets are governed by their respective provider terms. No repository-wide license is declared; consult the rights holders before redistribution or reuse. The [short report](docs/final_report_short.md) records the team and original study contributions.

## Repository map

- [src/](src/): datasets, models and training.
- [configs/](configs/): reproducible configurations and promoted presets.
- [scripts/](scripts/): training, baselines, ablations, studies, and analysis.
- [tests/](tests/): small local fixtures and developer checks.
- [docs/](docs/): original study reports, figures and detailed reproduction instructions.
