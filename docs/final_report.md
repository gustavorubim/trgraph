# Temporal-Relational Graph Neural Networks for Financial Fraud Detection

**Gustavo Rubim**  
**Michael Keading**

Georgia Institute of Technology CS 7643 Deep Learning, Spring 2026

---

## Abstract

This report presents a full model-evolution study for fraud detection on Elliptic++ and DGraphFin. The baseline matrix compares five models (MLP, Deep MLP, GraphSAGE, R-GCN, TR-GNN) across four dataset/split configurations. Baseline results show that graph message passing is the dominant performance driver and that TR-GNN is strongest on Elliptic++ TX (AP 0.5255 +/- 0.0042), while DGraphFin remains difficult (best baseline AP 0.0400 +/- 0.0009 by R-GCN on official split). We then run a one-at-a-time optimization study on DGraphFin to operationalize improvements. The winning cumulative preset (`I09_reverse_edges_relid + I00_sum_aggr`) raises TR-GNN AP from 0.0390 to 0.0561 on official split and from 0.0293 to 0.0440 on temporal split. The same preset also improves GraphSAGE and R-GCN, indicating a graph-construction and aggregation improvement rather than a TR-GNN-only effect. This report reorganizes all evidence into metric-specific tables, explicit decision gates, and a connected narrative from baseline to final architecture freeze.

---

## 1. Problem and Objectives

Financial fraud detection on transaction graphs is constrained by class imbalance, partial labels, and temporal drift. The objective of this work is not only to propose TR-GNN, but to identify which changes materially improve deployable performance under controlled multi-seed validation.

Primary objectives:
- Establish a baseline capability matrix across model families and dataset configurations.
- Isolate component effects through targeted ablations.
- Run an operational optimization loop (screen -> confirm -> cumulative) on DGraphFin.
- Freeze a final architecture/configuration backed by reproducible gains in the standard pipeline.

Success criteria:
- AP is the primary metric.
- Decisions are made with explicit gates, not single-run intuition.
- Final promoted gains transfer from study runner to normal training pipeline.

This objective defines the evidence flow used in Section 4.

---

## 2. Data and Experimental Setup

### 2.1 Dataset Matrix

**Table 1. Dataset summary used in the model-evolution study.**

| Property | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|
| Nodes | 203,769 | 1,268,260 | 3,700,550 | 3,700,550 |
| Edges | 234,355 | 2,868,964 | 4,300,999 | 4,300,999 |
| Features per node | 182 | 55 | 17 | 17 |
| Edge types | 1 | 1 | 11 | 11 |
| Time bins | 49 | 1 | 100 | 100 |
| Fraud rate on labeled nodes | 9.8% | 7.8% | 1.3% | 1.3% |
| Split strategy | Temporal | Random stratified | Official masks | Temporal split |

### 2.2 Shared Training Protocol

- Seeds: 42, 123, 456 (except screen-stage studies where noted).
- Primary metric: AP.
- Supporting metrics: AUROC, F1, Recall@100, Recall@1000.
- Unknown labels are excluded from loss/metrics and retained for message passing.
- Early stopping monitors validation AP.

This setup ensures metric comparability across Sections 4.1 to 4.4.

---

## 3. Method

### 3.1 Capability Ladder

Question/goal: What incremental capability does each model add?

```mermaid
flowchart LR
    A["MLP<br/>Node features only"] --> B["Deep MLP<br/>More capacity, no graph"];
    B --> C["GraphSAGE<br/>+ Neighborhood aggregation"];
    C --> D["R-GCN<br/>+ Relation-specific transforms"];
    D --> E["TR-GNN<br/>+ Temporal and relation embeddings in messages"];
```

**Figure 1.** Model capability ladder used in the baseline matrix.

Design choice: The ladder is used to attribute gains to structure, relations, and time.

### 3.2 TR-GNN Message-Passing Mechanics

Question/goal: How TR-GNN injects relation and time information.

```mermaid
flowchart TD
    N["Neighbor node state h_j"] --> CAT;
    R["Relation embedding e_rel(r)"] --> CAT;
    T["Time embedding e_time(t)"] --> CAT;
    CAT["Concatenate h_j + e_rel + e_time"] --> MLP1["Message MLP"];
    MLP1 --> AGG["Aggregate over neighbors"];
    AGG --> U["Update MLP"];
    H["Current node state h_i"] --> RES["Residual projection"];
    RES --> ADD["Add"];
    U --> ADD;
    ADD --> LN["LayerNorm"];
    LN --> OUT["Updated node state h_i_next"];
```

**Figure 2.** TR-GNN message -> aggregate -> update block with residual path.

Design choice: Relation/time toggles are ablated later to test causal contribution.

### 3.3 Training and Evaluation Pipeline

Question/goal: Make the training-to-decision path explicit.

```mermaid
flowchart TD
    A[Load data and preprocess] --> B[Build split masks]
    B --> C[Neighbor sampling batches]
    C --> D[Forward pass]
    D --> E[Loss on labeled nodes]
    E --> F[Backprop + optimizer step]
    F --> G[Validation AP]
    G --> H{Early stop?}
    H -- No --> C
    H -- Yes --> I[Select best checkpoint]
    I --> J[Tune threshold]
    J --> K[Test metrics]
    K --> L[Report tables and plots]
```

**Figure 3.** End-to-end pipeline from data loading to reported metrics.

Transition: With method fixed, Section 4 evaluates evidence in chronological decision order.

### 3.4 Ablation Taxonomy and Intent

Question/goal: Define what each ablation family is trying to falsify.

```mermaid
flowchart LR
    A[Ablation program] --> B[Component ablations]
    A --> C[Architecture ablations]
    A --> D[Sampling ablations]
    B --> B1[use_rel toggle]
    B --> B2[use_time toggle]
    C --> C1[Depth 1/2/3]
    D --> D1[Fanout small/medium/large]
```

**Figure 4.** Ablation taxonomy used before optimization-stage interventions.

---

## 4. Evidence-Driven Model Evolution

### 4.1 Baseline Matrix (5 Models x 4 Configurations)

Question/goal: What is the starting performance landscape before interventions?

Experiment design:
- 5 models evaluated on 4 dataset/split configurations.
- Means and standard deviations over seeds 42, 123, 456.
- AP-first reporting, then AUROC/F1/Recall.

Results (metric-specific tables):

**Table 2. Baseline AP (mean +/- std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.2140 +/- 0.0112 | 0.2291 +/- 0.0059 | 0.0268 +/- 0.0001 | 0.0173 +/- 0.0002 |
| Deep MLP | 0.3726 +/- 0.0707 | 0.3586 +/- 0.0389 | 0.0271 +/- 0.0002 | 0.0172 +/- 0.0001 |
| GraphSAGE | 0.5017 +/- 0.0236 | 0.4301 +/- 0.0013 | 0.0379 +/- 0.0005 | **0.0312 +/- 0.0001** |
| R-GCN | 0.5119 +/- 0.0192 | 0.4286 +/- 0.0022 | **0.0400 +/- 0.0009** | 0.0308 +/- 0.0007 |
| TR-GNN | **0.5255 +/- 0.0042** | **0.4311 +/- 0.0163** | 0.0390 +/- 0.0004 | 0.0293 +/- 0.0004 |

**Table 3. Baseline AUROC (mean +/- std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.7007 +/- 0.0054 | 0.7959 +/- 0.0081 | 0.7210 +/- 0.0019 | 0.7476 +/- 0.0038 |
| Deep MLP | 0.8011 +/- 0.0110 | 0.8374 +/- 0.0080 | 0.7243 +/- 0.0007 | 0.7498 +/- 0.0009 |
| GraphSAGE | 0.8675 +/- 0.0037 | 0.9034 +/- 0.0004 | 0.7596 +/- 0.0012 | **0.7965 +/- 0.0004** |
| R-GCN | 0.8826 +/- 0.0051 | **0.9038 +/- 0.0008** | **0.7652 +/- 0.0009** | 0.7959 +/- 0.0019 |
| TR-GNN | **0.8856 +/- 0.0036** | 0.9019 +/- 0.0021 | 0.7597 +/- 0.0024 | 0.7963 +/- 0.0008 |

**Table 4. Baseline F1 (mean +/- std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.3889 +/- 0.0184 | 0.4014 +/- 0.0090 | 0.0566 +/- 0.0008 | 0.0363 +/- 0.0019 |
| Deep MLP | 0.3361 +/- 0.0485 | 0.3939 +/- 0.0086 | 0.0580 +/- 0.0002 | 0.0370 +/- 0.0018 |
| GraphSAGE | 0.4531 +/- 0.0395 | 0.4648 +/- 0.0022 | 0.0809 +/- 0.0008 | **0.0726 +/- 0.0035** |
| R-GCN | **0.4713 +/- 0.0216** | 0.4655 +/- 0.0026 | **0.0867 +/- 0.0039** | 0.0724 +/- 0.0015 |
| TR-GNN | 0.4612 +/- 0.0080 | **0.4671 +/- 0.0019** | 0.0848 +/- 0.0020 | 0.0705 +/- 0.0012 |

**Table 5. Baseline Recall@100 (mean +/- std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.0596 +/- 0.0220 | 0.0069 +/- 0.0008 | 0.0023 +/- 0.0002 | 0.0013 +/- 0.0007 |
| Deep MLP | 0.1765 +/- 0.0434 | 0.0035 +/- 0.0035 | 0.0029 +/- 0.0011 | 0.0025 +/- 0.0007 |
| GraphSAGE | 0.2255 +/- 0.0106 | 0.0227 +/- 0.0006 | 0.0026 +/- 0.0004 | 0.0041 +/- 0.0009 |
| R-GCN | 0.2320 +/- 0.0064 | **0.0233 +/- 0.0000** | **0.0039 +/- 0.0011** | 0.0041 +/- 0.0003 |
| TR-GNN | **0.2337 +/- 0.0050** | 0.0204 +/- 0.0019 | **0.0039 +/- 0.0004** | **0.0047 +/- 0.0009** |

**Table 6. Baseline Recall@1000 (mean +/- std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.5098 +/- 0.0020 | 0.0598 +/- 0.0031 | 0.0193 +/- 0.0009 | 0.0157 +/- 0.0018 |
| Deep MLP | 0.5082 +/- 0.0058 | **0.1391 +/- 0.0233** | 0.0192 +/- 0.0007 | 0.0170 +/- 0.0025 |
| GraphSAGE | 0.5556 +/- 0.0220 | 0.1161 +/- 0.0018 | 0.0334 +/- 0.0025 | **0.0431 +/- 0.0007** |
| R-GCN | 0.5507 +/- 0.0141 | 0.1115 +/- 0.0021 | **0.0351 +/- 0.0032** | 0.0365 +/- 0.0012 |
| TR-GNN | **0.5564 +/- 0.0159** | 0.1379 +/- 0.0181 | 0.0343 +/- 0.0007 | 0.0306 +/- 0.0051 |

Curated main visual evidence:

![Figure 5. Elliptic++ TX model comparison.](figures/elliptic_tx_model_comparison.png)

![Figure 6. Elliptic++ Addr model comparison.](figures/elliptic_addr_model_comparison.png)

![Figure 7. DGraphFin official model comparison.](figures/dgraphfin_model_comparison.png)

![Figure 8. DGraphFin temporal model comparison.](figures/dgraphfin_temporal_model_comparison.png)

Decision/takeaway:
- Graph structure dominates gains versus feature-only baselines.
- TR-GNN is strongest on Elliptic++ TX.
- DGraphFin remains low-AP and becomes the optimization target.

Transition: The next step is to isolate TR-GNN component and architecture sensitivities before broader interventions.

See full plot set in Appendix B.1 to Appendix B.6.

### 4.2 Ablation Experiments (Components, Depth, Fanout)

Question/goal: Which core TR-GNN design choices are robust and which are fragile?

Experiment design:
- Seed-42 targeted ablations.
- Families: component toggles (`use_rel`, `use_time`), depth, and fanout.
- Report AP first, then AUROC.

Results:

**Table 7. Component ablation AP (seed 42).**

| Variant | use_rel | use_time | Elliptic++ TX AP | DGraphFin Official AP |
|---|:---:|:---:|---:|---:|
| TR-GNN full | Yes | Yes | 0.5200 | 0.0390 |
| No time | Yes | No | 0.4950 | **0.0400** |
| No relation | No | Yes | 0.5060 | 0.0380 |
| No both | No | No | **0.5210** | 0.0380 |

**Table 8. Component ablation AUROC (seed 42).**

| Variant | use_rel | use_time | Elliptic++ TX AUROC | DGraphFin Official AUROC |
|---|:---:|:---:|---:|---:|
| TR-GNN full | Yes | Yes | 0.8870 | 0.7560 |
| No time | Yes | No | 0.8800 | **0.7670** |
| No relation | No | Yes | 0.8770 | 0.7610 |
| No both | No | No | **0.8910** | 0.7590 |

**Table 9. Depth/Fanout ablation AP (seed 42).**

| Variant | Elliptic++ TX AP | DGraphFin Official AP |
|---|---:|---:|
| Depth 1 (1-hop) | 0.3320 | 0.0390 |
| Depth 2 (default) | 0.5160 | **0.0400** |
| Depth 3 (3-hop) | **0.5340** | 0.0370 |
| Fanout small [5,5] | 0.5000 | 0.0390 |
| Fanout medium [15,10] (default) | **0.5250** | 0.0350 |
| Fanout large [25,15] | 0.5170 | 0.0380 |

**Table 10. Depth/Fanout ablation AUROC (seed 42).**

| Variant | Elliptic++ TX AUROC | DGraphFin Official AUROC |
|---|---:|---:|
| Depth 1 (1-hop) | 0.8700 | 0.7590 |
| Depth 2 (default) | **0.8990** | **0.7620** |
| Depth 3 (3-hop) | 0.8840 | 0.7500 |
| Fanout small [5,5] | 0.8810 | 0.7590 |
| Fanout medium [15,10] (default) | 0.8880 | 0.7440 |
| Fanout large [25,15] | 0.8920 | 0.7560 |

Curated ablation visuals:

![Figure 9. Elliptic++ TX ablation AP deltas.](figures/elliptic_tx_ablation_deltas.png)

![Figure 10. DGraphFin ablation AP deltas.](figures/dgraphfin_ablation_deltas.png)

Decision/takeaway:
- No single local toggle consistently fixes DGraphFin AP.
- Results justify moving from static ablations to a controlled intervention study with promotion gates.

Transition: Section 4.3 applies this gate-driven intervention process.

See full plot set in Appendix B.1 to Appendix B.6.

### 4.3 One-at-a-Time Optimization Study on DGraphFin

Question/goal: Which interventions survive gated promotion under official and temporal splits?

Experiment design:
- Study config: `configs/studies/dgraphfin_oat.yaml`.
- Screen stage: seed 42.
- Confirm stage: seeds 42, 123, 456.
- Primary metric AP, tie-break Recall@100.
- Screen promotion rule: official dAP >= -0.0005.
- Confirm keep rules: official dAP >= +0.0010, official seed wins >= 2/3, temporal dAP >= -0.0005.

```mermaid
flowchart LR
    A[Intervention proposal] --> B[Screen stage\nSeed 42]
    B --> C{Pass screen gate?}
    C -- No --> X[Drop]
    C -- Yes --> D[Confirm stage\nSeeds 42,123,456]
    D --> E{Pass keep gates?}
    E -- No --> Y[Do not keep]
    E -- Yes --> F[Cumulative greedy path]
    F --> G[Promoted preset]
```

**Figure 11.** OAT decision flow used to move from intervention candidates to promoted preset.

Baseline means used in study:
- Screen baseline AP: official 0.0402, temporal 0.0281.
- Confirm baseline AP: official 0.0388, temporal 0.0292.

**Table 11. Intervention catalog (goal and expected bottleneck).**

| ID | Intervention | Goal | Expected bottleneck addressed |
|---|---|---|---|
| I00 | `sum_aggr` | Preserve neighborhood mass signal | Mean aggregation may over-normalize high-activity nodes |
| I01 | `focal_class_alpha` | Emphasize hard minority examples | Class imbalance underweights fraud errors |
| I02 | `class_balanced_ce` | Reweight by effective class counts | Static inverse-frequency weights may be miscalibrated |
| I03 | `balanced_pos_sampler` | Increase positive exposure per batch | Sparse positives may be under-sampled |
| I04 | `feature_scale_missing` | Normalize features + encode missingness | Feature scale mismatch and masked values |
| I05 | `relative_time_encoding` | Inject delta-time context | Absolute bins may miss temporal drift patterns |
| I06 | `quantile_time_bins` | Balance time-bin occupancy | Uniform bins may waste capacity on sparse periods |
| I07 | `causal_eval_mode` | Align eval with causal constraints | Non-causal leakage concerns |
| I08 | `attn_trgnn_layer` | Adaptive neighbor weighting | Mean/sum may underweight salient neighbors |
| I09 | `reverse_edges_relid` | Add reverse reachability with typed direction | Directed graph may hide reciprocal flow patterns |

**Table 12. Screen-stage AP deltas (seed 42).**

| Intervention | Screen dAP Official | Screen dAP Temporal | Promoted to confirm |
|---|---:|---:|:---:|
| I00_sum_aggr | +0.0015 | +0.0024 | Yes |
| I01_focal_class_alpha | -0.0134 | -0.0067 | No |
| I02_class_balanced_ce | -0.0025 | +0.0014 | No |
| I03_balanced_pos_sampler | -0.0127 | -0.0088 | No |
| I04_feature_scale_missing | -0.0002 | +0.0017 | Yes |
| I05_relative_time_encoding | +0.0039 | +0.0064 | Yes |
| I06_quantile_time_bins | -0.0018 | +0.0013 | No |
| I07_causal_eval_mode | -0.0011 | +0.0012 | No |
| I08_attn_trgnn_layer | +0.0000 | +0.0018 | Yes |
| I09_reverse_edges_relid | +0.0132 | +0.0148 | Yes |

**Table 13. Confirm-stage AP deltas (seeds 42,123,456).**

| Intervention | Confirm dAP Official | Confirm dAP Temporal | Keep |
|---|---:|---:|:---:|
| I00_sum_aggr | +0.0027 | +0.0012 | Yes |
| I04_feature_scale_missing | +0.0006 | +0.0004 | No |
| I05_relative_time_encoding | +0.0060 | +0.0039 | Yes |
| I08_attn_trgnn_layer | +0.0014 | +0.0000 | Yes |
| I09_reverse_edges_relid | +0.0144 | +0.0143 | Yes |

**Table 14. Cumulative greedy AP deltas.**

| Step | Candidate | Incremental dAP Official | Incremental dAP Temporal | Accepted | Cumulative label |
|---:|---|---:|---:|:---:|---|
| 1 | I09_reverse_edges_relid | +0.0153 | +0.0142 | Yes | I09_reverse_edges_relid |
| 2 | I05_relative_time_encoding | -0.0001 | -0.0004 | No | I09_reverse_edges_relid |
| 3 | I00_sum_aggr | +0.0016 | +0.0008 | Yes | I09_reverse_edges_relid+I00_sum_aggr |
| 4 | I08_attn_trgnn_layer | -0.0016 | -0.0006 | No | I09_reverse_edges_relid+I00_sum_aggr |

Decision/takeaway:
- The final promoted preset is `I09_reverse_edges_relid + I00_sum_aggr`.
- Winner is driven by directional reachability + aggregation semantics.

Transition: Section 4.4 validates whether study gains transfer to the standard pipeline.

### 4.4 External Validation of Promoted Presets

Question/goal: Do study-selected gains reproduce outside the study orchestration path?

Experiment design:
- Standard pipeline run:

`uv run python scripts/run_all.py --configs configs/dgraphfin_promoted.yaml configs/dgraphfin_temporal_promoted.yaml --seeds 42 123 456 --skip-download`

- Compare initial vs promoted metrics.

Results:

**Table 15. AP before vs after promoted presets by model.**

| Model | Official AP Initial | Official AP Promoted | Official dAP | Temporal AP Initial | Temporal AP Promoted | Temporal dAP |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0268 | 0.0268 | +0.0000 | 0.0173 | 0.0173 | +0.0000 |
| Deep MLP | 0.0271 | 0.0271 | +0.0000 | 0.0172 | 0.0172 | +0.0000 |
| GraphSAGE | 0.0379 | 0.0427 | +0.0048 | 0.0312 | 0.0345 | +0.0033 |
| R-GCN | 0.0401 | 0.0529 | +0.0128 | 0.0308 | 0.0436 | +0.0128 |
| TR-GNN | 0.0390 | 0.0561 | +0.0171 | 0.0293 | 0.0440 | +0.0147 |

**Table 16. TR-GNN AUROC before vs after promoted presets.**

| Split | Initial | Promoted | Delta |
|---|---:|---:|---:|
| Official | 0.7597 | 0.8276 | +0.0679 |
| Temporal | 0.7963 | 0.8542 | +0.0579 |

**Table 17. TR-GNN F1 before vs after promoted presets.**

| Split | Initial | Promoted | Delta |
|---|---:|---:|---:|
| Official | 0.0848 | 0.1061 | +0.0212 |
| Temporal | 0.0705 | 0.0928 | +0.0223 |

**Table 18. TR-GNN Recall@100 before vs after promoted presets.**

| Split | Initial | Promoted | Delta |
|---|---:|---:|---:|
| Official | 0.0039 | 0.0066 | +0.0027 |
| Temporal | 0.0047 | 0.0057 | +0.0011 |

**Table 19. TR-GNN Recall@1000 before vs after promoted presets.**

| Split | Initial | Promoted | Delta |
|---|---:|---:|---:|
| Official | 0.0343 | 0.0437 | +0.0095 |
| Temporal | 0.0306 | 0.0444 | +0.0138 |

Curated promoted visuals:

![Figure 12. DGraphFin promoted official model comparison.](figures/dgraphfin_promoted_model_comparison.png)

![Figure 13. DGraphFin promoted temporal model comparison.](figures/dgraphfin_temporal_promoted_model_comparison.png)

Consistency check:
- Study cumulative TR-GNN AP: official 0.0556, temporal 0.0442.
- External promoted TR-GNN AP: official 0.0561, temporal 0.0440.

Decision/takeaway:
- Promoted gains transfer from study runner to standard pipeline.
- Improvements apply to graph models broadly, not feature-only models.

Transition: Section 4.5 freezes the final promoted architecture and config.

See full promoted plot set in Appendix B.5 and Appendix B.6.

### 4.5 Final Architecture Freeze and Adopted Configuration

Question/goal: What is the final deployable architecture delta versus baseline TR-GNN?

```mermaid
flowchart LR
    A[Baseline TR-GNN] --> B[+ I09 reverse_edges_relid]
    B --> C[+ I00 sum_aggr]
    C --> D[Promoted TR-GNN preset]
    D --> E[configs/dgraphfin_promoted.yaml]
    D --> F[configs/dgraphfin_temporal_promoted.yaml]
```

**Figure 14.** Final architecture delta map from baseline to promoted preset.

Frozen settings:
- `dataset.add_reverse_edges = true`
- `model.aggr = sum`

This freeze closes the evidence loop and feeds the interpretation in Section 5.

---

## 5. Discussion

### 5.1 Why the winning changes likely worked

- `I09_reverse_edges_relid` was the largest single gain because it expanded directed reachability while preserving direction semantics through distinct relation IDs.
- `I00_sum_aggr` added incremental gains after `I09`, consistent with preserving neighborhood mass signals that mean aggregation can suppress.
- `I05_relative_time_encoding` and `I08_attn_trgnn_layer` were individually useful but did not survive cumulative combination with `I09+I00`.

### 5.2 Why some interventions underperformed

- `I01_focal_class_alpha` and `I03_balanced_pos_sampler` reduced AP in screen stage, likely due to calibration shift and excess false positives under extreme imbalance.
- `I02_class_balanced_ce`, `I06_quantile_time_bins`, and `I07_causal_eval_mode` produced weak or negative official deltas.
- `I04_feature_scale_missing` was stable but below keep threshold in confirm stage.

### 5.3 Limitations and risk

- Only two datasets were evaluated.
- DGraphFin remains low-absolute AP even after promotion.
- No formal significance tests beyond multi-seed stability checks.
- OAT process is decision-efficient but not exhaustive for high-order interactions.

Transition: Conclusion summarizes final operational recommendation and reproducibility path.

---

## 6. Conclusion and Reproducibility

This study demonstrates two connected outcomes. First, the baseline matrix and ablation evidence show that graph structure is the primary source of fraud-detection performance and that TR-GNN is strongest when temporal-relational signals are aligned with the right graph semantics. Second, the operational optimization loop (screen -> confirm -> cumulative) converts those insights into deployable gains on the hardest setting (DGraphFin), improving TR-GNN AP from 0.0390 to 0.0561 on official split and from 0.0293 to 0.0440 on temporal split, with gains reproduced in the standard pipeline. The value of our novel proposal is therefore dual: a temporal-relational message-passing architecture and a decision-driven methodology that reliably turns experimental findings into stable, auditable model improvements.

Final result:
- Official AP: 0.0390 -> 0.0561 (+0.0171)
- Temporal AP: 0.0293 -> 0.0440 (+0.0147)

Model-agnostic impact:
- GraphSAGE and R-GCN also improve under promoted presets.
- MLP and Deep MLP remain unchanged.

Operational recommendation:
1. Start from graph message passing as baseline capability.
2. Use gated intervention flow (screen -> confirm -> cumulative).
3. Freeze only interventions that survive multi-seed and cross-split constraints.

In practical terms, this work contributes more than a single model variant: it provides a reusable blueprint for how to evolve fraud GNN systems under real constraints, where robustness across seeds and splits matters as much as raw single-run performance.

Reproducibility artifacts:
- `configs/dgraphfin_promoted.yaml`
- `configs/dgraphfin_temporal_promoted.yaml`

---

## References

[1] Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., and Leiserson, C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. KDD Workshop on Anomaly Detection in Finance.

[2] Bellei, C., et al. (2024). Elliptic2: A Dataset for Financial Network Analysis. NeurIPS Datasets and Benchmarks Track.

[3] Huang, Y., et al. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. NeurIPS Datasets and Benchmarks Track.

[4] Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., and Welling, M. (2018). Modeling Relational Data with Graph Convolutional Networks. ESWC.

[5] Hamilton, W. L., Ying, R., and Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. NeurIPS.

[6] Kipf, T. N., and Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.

[7] Rossi, E., Chamberlain, B., Frasca, F., Eynard, D., Monti, F., and Bronstein, M. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. ICML Workshop on Graph Representation Learning.

[8] Xu, D., Ruan, C., Korpeoglu, E., Kumar, S., and Achan, K. (2020). Inductive Representation Learning on Temporal Graphs. ICLR.

[9] Lin, T.-Y., Goyal, P., Girshick, R., He, K., and Dollar, P. (2017). Focal Loss for Dense Object Detection. ICCV.

[10] Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daume III, H., and Crawford, K. (2021). Datasheets for Datasets. Communications of the ACM.

[11] Fey, M., and Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop on Representation Learning on Graphs and Manifolds.

[12] Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.

---

## Appendix A: Full Metric Tables

This appendix provides standalone metric tables matching the values used in Section 4.

### A.1 Baseline AP (same as Table 2)

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.2140 +/- 0.0112 | 0.2291 +/- 0.0059 | 0.0268 +/- 0.0001 | 0.0173 +/- 0.0002 |
| Deep MLP | 0.3726 +/- 0.0707 | 0.3586 +/- 0.0389 | 0.0271 +/- 0.0002 | 0.0172 +/- 0.0001 |
| GraphSAGE | 0.5017 +/- 0.0236 | 0.4301 +/- 0.0013 | 0.0379 +/- 0.0005 | 0.0312 +/- 0.0001 |
| R-GCN | 0.5119 +/- 0.0192 | 0.4286 +/- 0.0022 | 0.0400 +/- 0.0009 | 0.0308 +/- 0.0007 |
| TR-GNN | 0.5255 +/- 0.0042 | 0.4311 +/- 0.0163 | 0.0390 +/- 0.0004 | 0.0293 +/- 0.0004 |

### A.2 Baseline AUROC (same as Table 3)

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.7007 +/- 0.0054 | 0.7959 +/- 0.0081 | 0.7210 +/- 0.0019 | 0.7476 +/- 0.0038 |
| Deep MLP | 0.8011 +/- 0.0110 | 0.8374 +/- 0.0080 | 0.7243 +/- 0.0007 | 0.7498 +/- 0.0009 |
| GraphSAGE | 0.8675 +/- 0.0037 | 0.9034 +/- 0.0004 | 0.7596 +/- 0.0012 | 0.7965 +/- 0.0004 |
| R-GCN | 0.8826 +/- 0.0051 | 0.9038 +/- 0.0008 | 0.7652 +/- 0.0009 | 0.7959 +/- 0.0019 |
| TR-GNN | 0.8856 +/- 0.0036 | 0.9019 +/- 0.0021 | 0.7597 +/- 0.0024 | 0.7963 +/- 0.0008 |

### A.3 Baseline F1 (same as Table 4)

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.3889 +/- 0.0184 | 0.4014 +/- 0.0090 | 0.0566 +/- 0.0008 | 0.0363 +/- 0.0019 |
| Deep MLP | 0.3361 +/- 0.0485 | 0.3939 +/- 0.0086 | 0.0580 +/- 0.0002 | 0.0370 +/- 0.0018 |
| GraphSAGE | 0.4531 +/- 0.0395 | 0.4648 +/- 0.0022 | 0.0809 +/- 0.0008 | 0.0726 +/- 0.0035 |
| R-GCN | 0.4713 +/- 0.0216 | 0.4655 +/- 0.0026 | 0.0867 +/- 0.0039 | 0.0724 +/- 0.0015 |
| TR-GNN | 0.4612 +/- 0.0080 | 0.4671 +/- 0.0019 | 0.0848 +/- 0.0020 | 0.0705 +/- 0.0012 |

### A.4 Baseline Recall@100 (same as Table 5)

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.0596 +/- 0.0220 | 0.0069 +/- 0.0008 | 0.0023 +/- 0.0002 | 0.0013 +/- 0.0007 |
| Deep MLP | 0.1765 +/- 0.0434 | 0.0035 +/- 0.0035 | 0.0029 +/- 0.0011 | 0.0025 +/- 0.0007 |
| GraphSAGE | 0.2255 +/- 0.0106 | 0.0227 +/- 0.0006 | 0.0026 +/- 0.0004 | 0.0041 +/- 0.0009 |
| R-GCN | 0.2320 +/- 0.0064 | 0.0233 +/- 0.0000 | 0.0039 +/- 0.0011 | 0.0041 +/- 0.0003 |
| TR-GNN | 0.2337 +/- 0.0050 | 0.0204 +/- 0.0019 | 0.0039 +/- 0.0004 | 0.0047 +/- 0.0009 |

### A.5 Baseline Recall@1000 (same as Table 6)

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.5098 +/- 0.0020 | 0.0598 +/- 0.0031 | 0.0193 +/- 0.0009 | 0.0157 +/- 0.0018 |
| Deep MLP | 0.5082 +/- 0.0058 | 0.1391 +/- 0.0233 | 0.0192 +/- 0.0007 | 0.0170 +/- 0.0025 |
| GraphSAGE | 0.5556 +/- 0.0220 | 0.1161 +/- 0.0018 | 0.0334 +/- 0.0025 | 0.0431 +/- 0.0007 |
| R-GCN | 0.5507 +/- 0.0141 | 0.1115 +/- 0.0021 | 0.0351 +/- 0.0032 | 0.0365 +/- 0.0012 |
| TR-GNN | 0.5564 +/- 0.0159 | 0.1379 +/- 0.0181 | 0.0343 +/- 0.0007 | 0.0306 +/- 0.0051 |

### A.6 External validation deltas (same as Tables 15 to 19)

| Metric | Split | Initial | Promoted | Delta |
|---|---|---:|---:|---:|
| AP | Official | 0.0390 | 0.0561 | +0.0171 |
| AP | Temporal | 0.0293 | 0.0440 | +0.0147 |
| AUROC | Official | 0.7597 | 0.8276 | +0.0679 |
| AUROC | Temporal | 0.7963 | 0.8542 | +0.0579 |
| F1 | Official | 0.0848 | 0.1061 | +0.0212 |
| F1 | Temporal | 0.0705 | 0.0928 | +0.0223 |
| Recall@100 | Official | 0.0039 | 0.0066 | +0.0027 |
| Recall@100 | Temporal | 0.0047 | 0.0057 | +0.0011 |
| Recall@1000 | Official | 0.0343 | 0.0437 | +0.0095 |
| Recall@1000 | Temporal | 0.0306 | 0.0444 | +0.0138 |

---

## Appendix B: Full Empirical Figure Gallery

All empirical figures are included here for complete traceability. Main-text curated figures are a subset.

### B.1 Elliptic++ TX

![Figure B1. Elliptic++ TX training curves.](figures/elliptic_tx_training_curves.png)

![Figure B2. Elliptic++ TX model comparison.](figures/elliptic_tx_model_comparison.png)

![Figure B3. Elliptic++ TX ROC/PR curves.](figures/elliptic_tx_roc_pr_curves.png)

![Figure B4. Elliptic++ TX confusion matrices.](figures/elliptic_tx_confusion_matrices.png)

![Figure B5. Elliptic++ TX t-SNE embeddings.](figures/elliptic_tx_tsne_embeddings.png)

![Figure B6. Elliptic++ TX ablation deltas.](figures/elliptic_tx_ablation_deltas.png)

### B.2 Elliptic++ Addr

![Figure B7. Elliptic++ Addr training curves.](figures/elliptic_addr_training_curves.png)

![Figure B8. Elliptic++ Addr model comparison.](figures/elliptic_addr_model_comparison.png)

![Figure B9. Elliptic++ Addr ROC/PR curves.](figures/elliptic_addr_roc_pr_curves.png)

![Figure B10. Elliptic++ Addr confusion matrices.](figures/elliptic_addr_confusion_matrices.png)

![Figure B11. Elliptic++ Addr t-SNE embeddings.](figures/elliptic_addr_tsne_embeddings.png)

### B.3 DGraphFin Official (Initial)

![Figure B12. DGraphFin official training curves.](figures/dgraphfin_training_curves.png)

![Figure B13. DGraphFin official model comparison.](figures/dgraphfin_model_comparison.png)

![Figure B14. DGraphFin official ROC/PR curves.](figures/dgraphfin_roc_pr_curves.png)

![Figure B15. DGraphFin official confusion matrices.](figures/dgraphfin_confusion_matrices.png)

![Figure B16. DGraphFin official t-SNE embeddings.](figures/dgraphfin_tsne_embeddings.png)

![Figure B17. DGraphFin official ablation deltas.](figures/dgraphfin_ablation_deltas.png)

### B.4 DGraphFin Temporal (Initial)

![Figure B18. DGraphFin temporal training curves.](figures/dgraphfin_temporal_training_curves.png)

![Figure B19. DGraphFin temporal model comparison.](figures/dgraphfin_temporal_model_comparison.png)

![Figure B20. DGraphFin temporal ROC/PR curves.](figures/dgraphfin_temporal_roc_pr_curves.png)

![Figure B21. DGraphFin temporal confusion matrices.](figures/dgraphfin_temporal_confusion_matrices.png)

![Figure B22. DGraphFin temporal t-SNE embeddings.](figures/dgraphfin_temporal_tsne_embeddings.png)

### B.5 DGraphFin Official (Promoted)

![Figure B23. DGraphFin promoted official training curves.](figures/dgraphfin_promoted_training_curves.png)

![Figure B24. DGraphFin promoted official model comparison.](figures/dgraphfin_promoted_model_comparison.png)

![Figure B25. DGraphFin promoted official ROC/PR curves.](figures/dgraphfin_promoted_roc_pr_curves.png)

![Figure B26. DGraphFin promoted official confusion matrices.](figures/dgraphfin_promoted_confusion_matrices.png)

![Figure B27. DGraphFin promoted official t-SNE embeddings.](figures/dgraphfin_promoted_tsne_embeddings.png)

### B.6 DGraphFin Temporal (Promoted)

![Figure B28. DGraphFin promoted temporal training curves.](figures/dgraphfin_temporal_promoted_training_curves.png)

![Figure B29. DGraphFin promoted temporal model comparison.](figures/dgraphfin_temporal_promoted_model_comparison.png)

![Figure B30. DGraphFin promoted temporal ROC/PR curves.](figures/dgraphfin_temporal_promoted_roc_pr_curves.png)

![Figure B31. DGraphFin promoted temporal confusion matrices.](figures/dgraphfin_temporal_promoted_confusion_matrices.png)

![Figure B32. DGraphFin promoted temporal t-SNE embeddings.](figures/dgraphfin_temporal_promoted_tsne_embeddings.png)

---

## Appendix C: Study Protocol and Decision Gates

### C.1 OAT Protocol Summary

- Stage 1 (screen): run each intervention with seed 42.
- Stage 2 (confirm): run promoted interventions with seeds 42, 123, 456.
- Stage 3 (cumulative): greedily add confirmed interventions if incremental deltas remain positive under gate rules.

### C.2 Gate Definitions

- Primary metric: AP.
- Tie-break metric: Recall@100.
- Screen promote gate: official dAP >= -0.0005.
- Confirm keep gates:
  - official dAP >= +0.0010
  - official seed wins >= 2/3
  - temporal dAP >= -0.0005

### C.3 Rationale for These Gates

- The screen gate avoids discarding potentially useful interventions due to single-seed noise.
- Confirm gates enforce consistent official improvements while preventing temporal collapse.
- Cumulative stage prevents overfitting by testing interactions before final freeze.

### C.4 Final Promoted Preset

- `I09_reverse_edges_relid + I00_sum_aggr`
- Serialized in:
  - `configs/dgraphfin_promoted.yaml`
  - `configs/dgraphfin_temporal_promoted.yaml`

