# TR-GNN Improvement Hypotheses and Proposals

## 1) Current results say

From `results/*/*.json` (3 seeds: 42, 123, 456):

| Dataset | TR-GNN AP | Best baseline AP | Delta |
|---|---:|---:|---:|
| Elliptic TX | 0.5255 +- 0.0052 | 0.5119 (R-GCN) | +0.0136 |
| Elliptic Addr | 0.4311 +- 0.0200 | 0.4301 (GraphSAGE) | +0.0010 |
| DGraphFin (official) | 0.0390 +- 0.0005 | 0.0400 (R-GCN) | -0.0011 |
| DGraphFin (temporal) | 0.0293 +- 0.0005 | 0.0312 (GraphSAGE) | -0.0019 |

Observation: TR-GNN helps clearly on Elliptic TX, is neutral on Elliptic Addr, and underperforms on both DGraphFin setups.

Also important from single-seed ablations:
- `results/elliptic_tx/ablation_focal_seed42.json`: AP 0.5588 vs TR-GNN seed42 AP 0.5197.
- `results/dgraphfin/ablation_sum_aggr_seed42.json`: AP 0.0414 vs TR-GNN seed42 AP 0.0393.

These suggest there is still headroom, but it is configuration-dependent.

## 2) Code-level findings that likely limit gains

1. Temporal signal is encoded as absolute edge-time bucket, not relative time:
- `src/models/trgnn.py:52`
- `src/models/trgnn.py:103`
- `src/datasets/dgraphfin.py:196`

2. Message function is simple concat of `[x_j, rel_emb, time_emb]` with mean/sum aggregation, no attention/gating:
- `src/models/trgnn.py:52`

3. Evaluation is full-graph transductive with split masks, so future structure can still influence embeddings:
- `src/training/trainer.py:253`
- `src/training/trainer.py:294`

4. Focal loss uses scalar `alpha`, not class-conditional `alpha_t`, reducing minority-specific control:
- `src/training/losses.py:48`
- `src/training/losses.py:77`

5. Features are loaded directly with minimal preprocessing (NaN fill only, no normalization in loaders):
- `src/datasets/elliptic.py:92`
- `src/datasets/elliptic.py:163`
- `src/datasets/dgraphfin.py:59`

6. Hyperparameters are mostly fixed across datasets (same fanout, same dims, same LR/loss defaults):
- `configs/elliptic_tx.yaml`
- `configs/elliptic_addr.yaml`
- `configs/dgraphfin.yaml`
- `configs/dgraphfin_temporal.yaml`

## 3) Hypotheses and concrete proposals

### H1. Temporal information is currently too weak/noisy for DGraphFin.
Proposal:
1. Replace absolute time-only embedding with relative-time features.
2. Add `delta_t` encodings (log-scaled) and optionally a learnable time-decay gate.
3. Compare fixed-width bins vs quantile bins.

Why:
- Absolute bins often fail to generalize across time regimes; fraud patterns are recency-sensitive.

Expected impact:
- Mostly DGraphFin and DGraphFin-temporal AP.

### H2. TR message passing is underpowered for relation-time interactions.
Proposal:
1. Upgrade TR layer to attention/gated aggregation:
   - attention score from `(x_i, x_j, rel_emb, time_emb)`
   - weighted aggregation instead of plain mean.
2. Add relation-specific projections (or basis decomposition) before message MLP.

Why:
- Current layer treats all incoming neighbors equally once embedded.

Expected impact:
- Better separation of rare fraudulent neighborhood patterns.

### H3. Class imbalance handling is not yet optimized.
Proposal:
1. Fix focal implementation to use class-conditional alpha (`alpha_t`).
2. Add class-balanced loss option (effective number of samples).
3. Add positive-aware mini-batch sampling / hard negative mining.

Why:
- Fraud prevalence is extremely low on DGraphFin; loss and sampling dominate AP.

Expected impact:
- AP/Recall@K gains on both DGraphFin splits.

### H4. Current temporal evaluation/training setup may blur causality.
Proposal:
1. Add a strict causal mode: for validation/test, allow only edges up to split cutoff.
2. Report both transductive and causal metrics.

Why:
- Current setup can dilute measured value of explicit time modeling.

Expected impact:
- Clearer attribution of whether temporal modeling truly helps.

### H5. Feature preprocessing is leaving signal on the table.
Proposal:
1. Standardize numeric node features using train split stats.
2. For sentinel/missing values (e.g., -1 heavy in DGraphFin), add missing-indicator features.

Why:
- Scale mismatch and missing semantics can hurt all models, especially deep/GNN layers.

Expected impact:
- Broad improvement, often strongest for DGraphFin.

### H6. Global hyperparameter settings are too rigid.
Proposal:
1. Run dataset-specific tuning:
   - `rel_dim`, `time_dim`, `num_time_bins`
   - fanout schedules
   - LR, weight decay, dropout
2. Promote promising ablation variants to multi-seed runs:
   - Elliptic TX: `focal`, `sum_aggr`
   - DGraphFin: `sum_aggr`, `no_time`, depth/fanout variants

Why:
- Current one-size-fits-all setup is unlikely to be optimal across four very different graphs.

Expected impact:
- Moderate but reliable AP gains with low engineering risk.

### H7. Important graph signal may be missing in current views.
Proposal:
1. For Elliptic++, test a heterogeneous graph using `AddrTx` and `TxAddr` edges.
2. For DGraphFin, add reverse edges with separate relation IDs.

Why:
- Additional relation pathways may expose fraud flow patterns not visible in current single-view graphs.

Expected impact:
- Potential high gain, medium/high implementation complexity.

## 4) Prioritized implementation plan

### Phase A (fast, high ROI)
1. Loss and sampling improvements (H3).
2. Feature scaling + missing indicators (H5).
3. Multi-seed rerun of best ablation candidates (H6).

Success criteria:
- DGraphFin AP >= 0.0415 mean.
- DGraphFin-temporal AP >= 0.0310 mean.

### Phase B (medium effort, likely most important)
1. Relative-time encoding + quantile bins (H1).
2. Causal evaluation mode and report both settings (H4).

Success criteria:
- Temporal setups show consistent AP lift and better stability across seeds.

### Phase C (larger model changes)
1. Attention/gated TR layer (H2).
2. Heterogeneous/reverse-edge graph augmentation (H7).

Success criteria:
- TR-GNN re-establishes clear lead over R-GCN/GraphSAGE on at least 3/4 setups.

## 5) Minimal code change map

1. `src/training/losses.py`
- class-conditional focal alpha
- add class-balanced loss option

2. `src/datasets/dgraphfin.py`
- quantile time binning option
- feature scaling and missing indicators (config-controlled)

3. `src/datasets/elliptic.py`
- feature scaling (train-stat based)

4. `src/models/trgnn.py`
- relative-time input path
- optional attention/gated aggregation

5. `src/training/trainer.py`
- optional causal-eval path for temporal runs

6. `configs/*.yaml`
- dataset-specific hyperparameter blocks and ablation toggles

## 6) Recommended immediate next experiments

1. Multi-seed rerun of `focal` and `sum_aggr` on Elliptic TX.
2. Multi-seed rerun of `sum_aggr` and `no_time` on DGraphFin official.
3. Add class-conditional focal + rerun DGraphFin official/temporal.
4. Add feature scaling + rerun DGraphFin official/temporal.

