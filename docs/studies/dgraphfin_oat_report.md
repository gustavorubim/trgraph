# Study Report: dgraphfin_oat

## Baseline Metrics (Screen)

| Split | AP | AUROC | F1 | Recall@100 | Recall@1000 |
|---|---:|---:|---:|---:|---:|
| official | 0.0402 | 0.7621 | 0.0824 | 0.0039 | 0.0327 |
| temporal | 0.0281 | 0.7902 | 0.0648 | 0.0038 | 0.0284 |

## Baseline Metrics (Confirm)

| Split | AP | AUROC | F1 | Recall@100 | Recall@1000 |
|---|---:|---:|---:|---:|---:|
| official | 0.0388 | 0.7583 | 0.0809 | 0.0046 | 0.0344 |
| temporal | 0.0292 | 0.7967 | 0.0718 | 0.0039 | 0.0299 |

## Promotions After Screen

- `I00_sum_aggr`
- `I04_feature_scale_missing`
- `I05_relative_time_encoding`
- `I08_attn_trgnn_layer`
- `I09_reverse_edges_relid`

## Confirm Decisions

| Intervention | Keep | Official dAP | Temporal dAP | Official dRecall@100 | Official seed wins |
|---|---:|---:|---:|---:|---:|
| I00_sum_aggr | True | 0.0027 | 0.0012 | -0.0003 | 3 |
| I04_feature_scale_missing | False | 0.0006 | 0.0004 | 0.0006 | 3 |
| I05_relative_time_encoding | True | 0.0060 | 0.0039 | 0.0011 | 3 |
| I08_attn_trgnn_layer | True | 0.0014 | 0.0000 | -0.0001 | 3 |
| I09_reverse_edges_relid | True | 0.0144 | 0.0143 | 0.0003 | 3 |

## Cumulative Greedy Path

| Step | Candidate | Accepted | Incremental Official dAP | Incremental Temporal dAP | Current Label |
|---:|---|---:|---:|---:|---|
| 1 | I09_reverse_edges_relid | True | 0.0153 | 0.0142 | I09_reverse_edges_relid |
| 2 | I05_relative_time_encoding | False | -0.0001 | -0.0004 | I09_reverse_edges_relid |
| 3 | I00_sum_aggr | True | 0.0016 | 0.0008 | I09_reverse_edges_relid+I00_sum_aggr |
| 4 | I08_attn_trgnn_layer | False | -0.0016 | -0.0006 | I09_reverse_edges_relid+I00_sum_aggr |

## Study Plots

- `results/studies/dgraphfin_oat/plots/screen_official_ap_delta.png`
- `results/studies/dgraphfin_oat/plots/confirm_official_ap_delta.png`
- `results/studies/dgraphfin_oat/plots/confirm_temporal_ap_delta.png`
- `results/studies/dgraphfin_oat/plots/confirm_official_recall100_delta.png`
- `results/studies/dgraphfin_oat/plots/cumulative_incremental_ap.png`
