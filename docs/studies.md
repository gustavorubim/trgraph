# DGraphFin OAT Study Design

## 1. Purpose

This document defines the one-at-a-time (OAT) study used to evaluate TR-GNN enhancements on DGraphFin in a controlled and reproducible way.

Goal:
- Test each proposed change independently against a fixed baseline.
- Keep only changes that show stable improvement.
- Build a cumulative model by greedily adding kept changes.

Primary reference files:
- `configs/studies/dgraphfin_oat.yaml`
- `scripts/run_study.py`
- `scripts/summarize_study.py`
- `docs/hypotesis.md`

## 2. Study Scope

Datasets/configs:
- Official split: `configs/dgraphfin.yaml`
- Temporal split: `configs/dgraphfin_temporal.yaml`

Run budget:
- Screen stage: seed `[42]`
- Confirm stage: seeds `[42, 123, 456]`

Metrics:
- Primary metric: `AP`
- Tie-break metric: `Recall@100`

## 3. Study Pipeline

### Stage A: Baseline
- Run baseline TR-GNN on both splits for screen and confirm seeds.
- Baseline is the reference for all deltas.

### Stage B: Independent OAT Screen
- Run each intervention (`I00` to `I09`) independently on both splits with seed `42`.
- Promotion rule (official split):
  - promote if `AP_delta_screen >= -0.0005`

### Stage C: Independent OAT Confirm
- Run promoted interventions on both splits with seeds `42,123,456`.
- Keep rule:
  - official mean AP delta `>= +0.001`
  - official seed wins `>= 2/3`
  - temporal mean AP delta `>= -0.0005`

### Stage D: Cumulative Greedy Build
- Sort kept interventions by:
  1. official AP delta (desc)
  2. official Recall@100 delta (desc)
- Add one candidate at a time to current cumulative config.
- Accept candidate if incremental deltas satisfy:
  - official incremental AP delta `>= +0.0005`
  - temporal incremental AP delta `>= -0.0005`
- Stop when remaining candidates fail acceptance.

## 4. Intervention Tests and Hypothesis Mapping

| Test ID | Intervention | Config change | Associated hypothesis | Expected effect |
|---|---|---|---|---|
| `I00_sum_aggr` | Sum aggregation | `model.aggr: sum` | H2, H6 | Better signal accumulation on sparse/rare fraud neighborhoods |
| `I01_focal_class_alpha` | Focal with class alpha | `training.loss_type: focal_class_alpha` | H3 | Better minority-focus, AP lift under extreme imbalance |
| `I02_class_balanced_ce` | Effective-number CE | `training.loss_type: class_balanced_ce` | H3 | More stable class weighting than plain inverse-frequency |
| `I03_balanced_pos_sampler` | Positive-aware sampling | `training.sampler_type: balanced_pos` | H3 | Better training signal for fraud class per batch |
| `I04_feature_scale_missing` | Feature preprocessing | `dataset.feature_scaling: zscore_train`, `dataset.missing_indicators: true` | H5 | Better feature conditioning and missing-value semantics |
| `I05_relative_time_encoding` | Relative time embeddings | `model.time_encoding: relative` | H1 | Temporal encoding better aligned with recency effects |
| `I06_quantile_time_bins` | Quantile time bucketing | `dataset.time_binning: quantile` | H1 | More balanced temporal resolution than uniform bins |
| `I07_causal_eval_mode` | Causal evaluation mask | `training.eval_mode: causal` | H4 | More realistic temporal generalization assessment |
| `I08_attn_trgnn_layer` | Attention aggregation | `model.aggr: attn`, `model.attn_heads: 4` | H2 | Better neighbor importance weighting in TR messages |
| `I09_reverse_edges_relid` | Reverse-edge augmentation | `dataset.add_reverse_edges: true` | H7 | Captures reciprocal flow patterns and directional asymmetry |

Hypothesis IDs correspond to `docs/hypotesis.md`:
- H1 temporal representation quality
- H2 message-passing expressiveness
- H3 imbalance-focused optimization
- H4 causal vs transductive evaluation
- H5 feature preprocessing
- H6 dataset-specific tuning/hyperparameter rigidity
- H7 missing structural signal

## 5. Decision Logic (Exact)

Screen promotion:
- `ap(variant_screen_official) - ap(baseline_screen_official) >= -0.0005`

Confirm keep:
- `mean_ap_delta_official >= +0.001`
- `seed_wins_official >= 2`
- `mean_ap_delta_temporal >= -0.0005`

Cumulative accept:
- `incremental_ap_delta_official >= +0.0005`
- `incremental_ap_delta_temporal >= -0.0005`

## 6. Outputs and Artifacts

Generated under `results/studies/dgraphfin_oat/`:
- `runs.csv`: all executed runs with metrics and metadata
- `decisions.json`: promoted/kept interventions and deltas
- `cumulative_path.csv`: greedy acceptance trace
- `artifacts/official/*.json` and `artifacts/temporal/*.json`: per-run trainer outputs

Generated report:
- `docs/studies/dgraphfin_oat_report.md`

## 7. Reproducible Commands

Run full study:

```bash
python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage all
```

Run summary report:

```bash
python scripts/summarize_study.py --manifest configs/studies/dgraphfin_oat.yaml
```

Run stage by stage:

```bash
python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage baseline
python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage screen
python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage confirm
python scripts/run_study.py --manifest configs/studies/dgraphfin_oat.yaml --stage cumulative
```

