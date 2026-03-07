# Temporal-Relational Graph Neural Networks for Financial Fraud Detection

**Gustavo Rubim, Michael Keading**

Georgia Institute of Technology CS 7643 Deep Learning, Spring 2026

---

**Table 0. Team contributions.**

| Team member | Technical contributions |
|---|---|
| Gustavo Rubim | Contributed equally to problem formulation, model implementation, experiment design, result analysis, figure preparation, and report writing. |
| Michael Keading | Contributed equally to problem formulation, model implementation, experiment design, result analysis, figure preparation, and report writing. |

## Abstract

Financial fraud detection on graphs is challenging because transaction networks are temporal, relational, and extremely imbalanced. In this project, we study whether temporal-relational graph neural networks improve node-level fraud detection on two public benchmarks, Elliptic++ and DGraphFin. We evaluate models using Average Precision and pair the core architecture with a structured one-at-a-time optimization protocol over graph construction, model design, and loss choices. Our results indicate that graph-aware architectural decisions matter more than standard loss reweighting on the hardest benchmark: preserving temporal information, modeling relation types, and adding reverse edges were more important than focal or class-balanced losses under severe imbalance. Overall, the project supports temporal-relational message passing as a useful direction for financial fraud detection and identifies graph construction as a primary driver of performance.

## 1. Introduction

### 1.1 Background and Motivation

Fraud detection is hard because the suspicious cases are rare and often only make sense when the full pattern of interactions is visible. In this project, we tested whether a model that uses those connections, their order in time, and their types can rank suspicious cases better on public fraud datasets. If that ranking improves, investigators can review a shorter and more useful list of alerts instead of spending time on many low-value cases.

From a deep learning perspective, the goal was to test whether targeted enhancements to graph neural networks improve fraud detection on financial graphs. We focus on a class-relevant modeling question: when the data are sparse, highly imbalanced, and relational, which parts of a GNN matter most for performance? In particular, we study whether temporal and relation-aware message passing improves learned node representations beyond standard GNN baselines, and whether those architectural changes matter more than loss-level tuning on difficult fraud benchmarks.

Financial fraud costs the global economy over $5 trillion annually, with transaction-level detection remaining one of the hardest challenges in applied machine learning [1]. Traditional rule-based systems fail to adapt to evolving fraud patterns, while tabular classifiers discard the rich relational structure embedded in transaction networks. Graph Neural Networks (GNNs) offer a principled way to exploit this structure: by propagating information along edges that represent real financial relationships, GNNs can capture multi-hop behavioral patterns invisible to node-level models.

However, financial graphs present unique difficulties that generic GNNs are not designed to handle. First, transactions carry temporal semantics: the order and timing of interactions distinguish legitimate usage from fraudulent bursts. Second, edges encode heterogeneous relationships (e.g., different transaction types or social connections), and collapsing them into a single edge type discards discriminative signal. Third, fraud is extremely rare: real-world fraud rates of 1–10% create severe class imbalance where standard training objectives fail to prioritize the minority class.

These challenges motivate a temporal-relational approach to graph-based fraud detection. By injecting learned time and relation embeddings directly into the message-passing computation, the model can distinguish between structurally similar neighborhoods that differ in their temporal and relational signatures. Beyond the model itself, the scale and imbalance of fraud graphs demand a systematic optimization methodology; ad-hoc hyperparameter tuning is unlikely to identify the structural interventions needed to improve performance on the hardest benchmarks.

### 1.2 Problem Statement

We classify fraudulent nodes on two public financial graph benchmarks: Elliptic++ [1, 2] and DGraphFin [3], using temporal-relational GNNs. Average Precision (AP) is the primary evaluation metric, chosen because it directly measures ranking quality under class imbalance without requiring a fixed decision threshold.

### 1.3 Related Work

**Graph-based fraud detection.** Weber et al. [1] introduced Elliptic for Bitcoin AML; Bellei et al. [2] extended it to Elliptic++ with address-level views. Huang et al. [3] proposed DGraphFin with 3.7M nodes and 11 edge types, establishing benchmarks where TGAT achieved AP 0.044 on a random split with undirected edges.

**GNN architectures.** GCN [6] introduced spectral-inspired aggregation; GraphSAGE [5] scaled via neighborhood sampling; R-GCN [4] added relation-specific weight matrices for heterogeneous graphs.

**Temporal graph learning.** TGN [7] and TGAT [8] inject temporal information via memory modules and temporal attention, respectively. TR-GNN uses a simpler approach: learned time embeddings concatenated into messages, trading architectural complexity for training stability under extreme class imbalance.

**Loss functions for imbalance.** Focal loss [9] down-weights easy examples. We test focal, class-balanced CE, and positive sampling as interventions, finding that graph-construction changes outperform loss-side adjustments on DGraphFin.

TR-GNN contributes a lightweight temporal-relational message-passing design paired with a structured one-at-a-time (OAT) optimization workflow for systematic GNN improvement in this project.

---

## 2. Approach

### 2.1 Datasets

**Table 1. Dataset summary.**

| Property | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|
| Nodes | 203,769 | 1,268,260 | 3,700,550 | 3,700,550 |
| Edges | 234,355 | 2,868,964 | 4,300,999 | 4,300,999 |
| Features/node | 182 | 55 | 17 | 17 |
| Edge types | 1 | 1 | 11 | 11 |
| Time bins | 49 | 1 | 100 | 100 |
| Fraud rate | 9.8% | 7.8% | 1.3% | 1.3% |
| Split strategy | Temporal | Random stratified | Official masks | Temporal split |

**Elliptic++ TX** represents Bitcoin transactions across 49 temporal batches with 182 features per node. The split respects transaction ordering in the labels, but evaluation remains transductive: supervision is time-ordered while graph structure is still shared for message passing.

**Elliptic++ Addr** aggregates transactions to the wallet level, producing a denser graph (avg degree 6.97 vs 2.30) with hub-dominated topology.

**DGraphFin** is a large-scale directed social graph with 11 edge types and extreme class imbalance (1.3% fraud). Nearly 50% of features are missing (encoded as -1), and the graph has uniformly low degree (median 2), making fraud signal propagation a central challenge.

Both datasets are public research benchmarks released by prior academic work [1-3]. The labels indicate fraudulent versus non-fraudulent nodes as defined by the dataset creators, but many nodes are unlabeled and were kept only as graph context during message passing. That setup is useful because it preserves the surrounding network, but it also means label coverage is incomplete. DGraphFin is especially difficult because of heavy feature missingness, while both datasets are anonymized, limiting any fairness analysis to the metadata made available by the benchmark papers.

### 2.2 Model Architecture

We define a capability ladder of five models, each adding one conceptual capability over its predecessor:

![Figure 1. Model capability ladder from MLP to TR-GNN.](figures/figure1_capability_ladder.png)

**Figure 1.** Model capability ladder. Each step isolates the contribution of structure, relations, and time.

**TR-GNN** (ours) injects learned relation and time embeddings directly into message computation before aggregation:

![Figure 2. TR-GNN message-passing block.](figures/figure2_trgnn_block.png)

**Figure 2.** TR-GNN message-passing block. Neighbor features are concatenated with relation and time embeddings, passed through a message MLP, aggregated, then combined with the current node state via residual connection and layer normalization.

The relation and time embedding toggles are independently ablatable, enabling controlled component-attribution testing.

### 2.3 Training Details

All models share a common training protocol implemented in PyTorch [11] with PyTorch Geometric [12]:

- **Optimizer:** Adam [13] with learning rate 0.001 and weight decay 1e-4, chosen for stable convergence under sparse gradients from imbalanced classes.

- **Loss:** Weighted cross-entropy with class weights computed from training split label frequencies, ensuring the loss is calibrated to each dataset's imbalance ratio.

- **Architecture:** hidden_dim=128, 2 GNN layers, dropout=0.3, relation embedding dim=32, time embedding dim=32.

- **Sampling:** Neighbor sampling with fanout [15, 10] (2-hop), batch_size=1024. This samples a fixed-size neighborhood per node to enable mini-batch training on million-node graphs.

- **Training:** 200 maximum epochs with early stopping (patience=20) monitoring validation AP.

- **Seeds:** 42, 123, 456 for multi-seed stability. Reported standard deviations use population std across the three seeds.

- **Preprocessing:** Node features are z-score normalized using train-split statistics only to prevent data leakage. On DGraphFin, missing values (encoded as -1) are left as-is after normalization.

- **Labels:** Unknown labels are excluded from loss and metrics but retained for message passing, preserving graph connectivity.

From a deep learning perspective, the learned parameters are the hidden layers in the MLP baselines, the graph convolution weights, the relation embeddings, the time embeddings, the TR-GNN message and update MLPs, and the final classifier head. The non-learned parts are the split masks, class-weight calculation, neighbor-sampling procedure, early-stopping rule, evaluation metrics, and OAT promotion gates. Inputs are node features plus typed graph edges and optional time bins; outputs are fraud logits that are converted into ranking metrics such as AP, AUROC, and F1. The main code resources used in this repo were `scripts/run_baselines.py`, `scripts/run_trgnn.py`, `scripts/run_study.py`, and `scripts/run_all.py`.

### 2.4 Experimental Protocol

Our methodology has two phases. **Phase 1** compares baselines across five models on four dataset/split configurations (Section 3.1), followed by ablation studies (Section 3.2) to identify fragile versus robust design choices. **Phase 2** applies a one-at-a-time (OAT) optimization study on DGraphFin (Section 3.3), where the baseline AP floor motivated systematic intervention testing.

The main new element in the project is the combination of a simple temporal-relational message construction with a gated OAT workflow that turns ablation results into a reproducible model-selection process.

The OAT protocol uses a gated screen-confirm-cumulative flow:

![Figure 3. OAT decision flow.](figures/figure3_oat_flow.png)

**Figure 3.** OAT decision flow. Each intervention must pass explicit gates before promotion: screen on one seed to filter noise, confirm on three seeds for robustness, then cumulative testing for interaction effects.

---

## 3. Experiments and Results

### 3.1 Baseline Results

Five models were evaluated on all four dataset/split configurations with 3-seed mean and standard deviation.

**Table 2. Baseline AP (mean ± std, 3 seeds).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.2140 ± 0.0112 | 0.2291 ± 0.0059 | 0.0268 ± 0.0001 | 0.0173 ± 0.0002 |
| Deep MLP | 0.3726 ± 0.0707 | 0.3586 ± 0.0389 | 0.0271 ± 0.0002 | 0.0172 ± 0.0001 |
| GraphSAGE | 0.5017 ± 0.0236 | 0.4301 ± 0.0013 | 0.0379 ± 0.0005 | **0.0312 ± 0.0001** |
| R-GCN | 0.5119 ± 0.0192 | 0.4286 ± 0.0022 | **0.0400 ± 0.0009** | 0.0308 ± 0.0007 |
| TR-GNN | **0.5255 ± 0.0042** | **0.4311 ± 0.0163** | 0.0390 ± 0.0004 | 0.0293 ± 0.0004 |

**Key findings.** Graph structure is a major performance driver: GNN models improve AP over MLP by 1.5x-2.4x on every configuration. TR-GNN attains the highest AP on Elliptic++ TX (0.5255), which is consistent with temporal-relational message passing being useful when temporal signal is well-structured. DGraphFin remains difficult for all models (best baseline AP 0.0400), with all models above the random baseline (~0.013) but still low in absolute AP. This performance gap motivated the systematic optimization study.

### 3.2 Ablation Study

Ablations on seed 42 tested component toggles (relation/time embeddings), loss variants (focal), aggregation (sum vs mean), depth (1/2/3 layers), and fanout sizes.

**Table 3. Top ablation results (seed 42 AP).**

| Intervention | Direction | Elliptic++ TX AP | DGraphFin Official AP |
|---|---|---:|---:|
| Sum aggregation | vs baseline | 0.5364 (+3.2%) | 0.0414 (+5.3%) |
| Focal loss | vs baseline | 0.5588 (+7.5%) | 0.0361 (-8.1%) |
| Depth 3 | vs depth 2 | 0.5341 (+3.5%) | 0.0370 (-7.3%) |
| No time embed | vs full | 0.4950 (-4.8%) | 0.0404 (+2.8%) |
| No relation embed | vs full | 0.5058 (-2.7%) | 0.0384 (-2.3%) |
| Baseline (depth 2) | reference | 0.5197 | 0.0393 |

**Key insight.** Focal loss helps Elliptic++ TX (+7.5% relative AP, where 9.8% fraud rate provides adequate positive signal) but hurts DGraphFin (-8.1%, where 1.3% fraud rate suggests the bottleneck is signal propagation rather than loss calibration). Sum aggregation helps in the ablation settings shown here, and reverse edges are strongly beneficial in the DGraphFin OAT study, pointing toward graph-construction interventions rather than loss-only adjustments.

### 3.3 OAT Optimization

The first things we tried were stronger baselines and local TR-GNN ablations. Those steps helped us understand the problem and improved Elliptic++ results, but they did not solve DGraphFin, so we moved to a more systematic intervention study.

Ten interventions derived from a systematic bottleneck analysis were tested through the gated OAT protocol on DGraphFin.

**Table 4. OAT funnel summary.**

| Stage | Intervention | dAP Official | dAP Temporal | Decision | Rationale |
|---|---|---:|---:|---|---|
| Screen | I09 reverse edges | +0.0132 | +0.0148 | Promote | Strong gain both splits |
| Screen | I00 sum aggregation | +0.0015 | +0.0024 | Promote | Positive both splits |
| Screen | I05 relative time | +0.0039 | +0.0064 | Promote | Positive both splits |
| Screen | I08 attention layer | +0.0000 | +0.0018 | Promote | Non-negative official |
| Screen | I04 feature scaling | -0.0002 | +0.0017 | Promote | Within tolerance |
| Screen | I01 focal loss | -0.0134 | -0.0067 | Drop | Negative both splits |
| Screen | I02 balanced CE | -0.0025 | +0.0014 | Drop | Below official gate |
| Screen | I03 pos sampler | -0.0127 | -0.0088 | Drop | Negative both splits |
| Screen | I06 quantile time | -0.0018 | +0.0013 | Drop | Below official gate |
| Screen | I07 causal eval | -0.0011 | +0.0012 | Drop | Below official gate |
| Confirm | I09 reverse edges | +0.0144 | +0.0143 | Keep | Robust across 3 seeds |
| Confirm | I00 sum aggregation | +0.0027 | +0.0012 | Keep | Above gate threshold |
| Confirm | I05 relative time | +0.0060 | +0.0039 | Keep | Above gate threshold |
| Confirm | I08 attention layer | +0.0014 | +0.0000 | Keep | Marginal but positive |
| Confirm | I04 feature scaling | +0.0006 | +0.0004 | Reject | Below +0.001 gate |
| Cumulate | I09 (first) | +0.0153 | +0.0142 | Accept | Strong incremental gain |
| Cumulate | I05 (after I09) | -0.0001 | -0.0004 | Reject | No incremental gain |
| Cumulate | I00 (after I09) | +0.0016 | +0.0008 | Accept | Positive increment |
| Cumulate | I08 (after I09+I00) | -0.0016 | -0.0006 | Reject | Negative interaction |

The final promoted preset is **reverse edges + sum aggregation**. Notably, I05 (relative time) and I08 (attention) were individually useful but did not survive cumulative combination. Reverse edges may already capture much of the signal these interventions targeted independently.

![Figure 4. Incremental AP during the cumulative OAT stage.](figures/cumulative_incremental_ap.png)

**Figure 4.** Reverse edges provide most of the gain, sum aggregation adds a smaller positive increment, and later additions do not survive cumulative testing.

### 3.4 Final Promoted Results

The promoted preset (reverse edges + sum aggregation) was validated in the standard training pipeline with 3-seed evaluation.

**Table 5. TR-GNN improvement summary: baseline vs promoted.**

| Split | Metric | Baseline | Promoted | Delta | Relative |
|---|---|---:|---:|---:|---:|
| Official | AP | 0.0390 | 0.0561 | +0.0171 | +43.8% |
| Official | AUROC | 0.7597 | 0.8276 | +0.0679 | +8.9% |
| Official | F1 | 0.0848 | 0.1061 | +0.0212 | +25.0% |
| Temporal | AP | 0.0293 | 0.0440 | +0.0147 | +50.2% |
| Temporal | AUROC | 0.7963 | 0.8542 | +0.0579 | +7.3% |
| Temporal | F1 | 0.0705 | 0.0928 | +0.0223 | +31.6% |

![Figure 5. DGraphFin AP before vs after promoted preset by model.](figures/dgraphfin_before_after_ap.png)

**Figure 5.** Baseline vs promoted AP for all models on DGraphFin. MLP and Deep MLP are unaffected (no graph structure); graph models improve monotonically, with TR-GNN showing the largest gain (+43.8% official, +50.2% temporal).

The promoted preset improves all graph models on DGraphFin: GraphSAGE official AP improves by +0.0048, R-GCN by +0.0128, and TR-GNN by +0.0171. Study-runner and standard-pipeline results are close (study: 0.0556/0.0442; pipeline: 0.0561/0.0440), which suggests the gains transfer reliably across the two execution paths used in this repo.

![Figure 6. DGraphFin training loss and validation AP curves.](figures/dgraphfin_promoted_training_curves.png)

**Figure 6.** Training loss keeps decreasing after validation AP has mostly flattened, so early stopping is necessary. The gap indicates mild overfitting pressure on DGraphFin, but validation AP remains stable near the selected epochs rather than collapsing.

![Figure 7. DGraphFin promoted ROC and precision-recall curves.](figures/dgraphfin_promoted_roc_pr_curves.png)

**Figure 7.** ROC and precision-recall curves on DGraphFin after promotion. Under heavy class imbalance, the precision-recall panel is the more informative view, and it shows the graph models maintaining a consistent advantage over the feature-only baselines.

---

## 4. Discussion

### 4.1 Analysis

**Why reverse edges work.** Adding reverse edges with distinct relation IDs doubles reachability while preserving directionality. In DGraphFin's directed social graph, forward-only message passing hides incoming relational context. Reverse edges let the model encode both "sent to" and "received from" patterns, which is semantically meaningful for fraud detection where asymmetric interaction patterns are a key signal. This produced the largest single gain (+0.0153 incremental dAP).

**Why sum aggregation helps.** Under mean aggregation, a node with 50 neighbors and one with 2 neighbors produce same-scale messages, losing a degree signal known to differentiate fraudsters. The DGraphFin paper [3] shows that fraudster out-degree distributions differ from normal nodes. Sum aggregation preserves this neighborhood mass information (+0.0016 incremental dAP after reverse edges).

**Why focal loss failed on DGraphFin.** Focal loss helps Elliptic++ TX (9.8% fraud, fragmented into 49 components) because positives appear in many local neighborhoods and focal loss concentrates gradient on hard boundary cases. At DGraphFin's 1.3% fraud rate with uniformly sparse connectivity (median degree 2), the baseline positive signal reaching any node is already extremely weak. Focal reweighting shifts the decision boundary without improving underlying ranking, producing a -8.1% relative AP drop. Loss calibration is only effective when graph-level signal propagation is already adequate.

**Depth interaction.** Depth 3 helps Elliptic++ TX because fragmented components mean extended receptive fields gather useful local context. On DGraphFin, where median degree is 2, a third hop mostly pulls in uninformative neighbors, leading to over-smoothing (AP drops from 0.0399 to 0.0370).

### 4.2 Comparison to Published Work

**Table 6. DGraphFin comparison to published benchmark.**

| Method | Split | Edges | AP | AUC |
|---|---|---|---:|---:|
| TGAT (Huang et al. [3]) | Random 70/15/15 | Undirected | 0.044 | 0.792 |
| TR-GNN (ours, promoted) | Official masks | Directed + reverse | 0.056 | 0.828 |
| TR-GNN (ours, baseline) | Official masks | Directed only | 0.039 | 0.760 |

The splits and graph construction differ, so this is not a direct comparison. However, the result is structurally informative: the DGraphFin paper's undirected edges implicitly double reachability (conceptually similar to our typed reverse edges). Our AP advantage may stem from preserving directionality via separate relation IDs rather than collapsing to undirected; each direction carries distinct semantics that undirected edges conflate. The baseline TR-GNN without reverse edges (AP 0.039) falls below their TGAT, consistent with bidirectional reachability being a prerequisite for competitive performance.

### 4.3 Problems Encountered

Before running the full study, we expected three main risks: severe class imbalance, weak signal propagation in sparse graphs, and temporal evaluation that would still be easier than true streaming deployment because message passing remains transductive. The experiments confirmed the first two risks strongly and left the third as an unresolved limitation.

**Extreme class imbalance on DGraphFin.** With only 1.3% fraud among labeled nodes and 2.5M unlabeled background nodes, all baseline models produced AP below 0.04. Standard loss-side interventions (focal loss, class-balanced CE, positive sampling) all failed the screen stage; the bottleneck was graph-level signal propagation, not loss calibration. This required shifting focus to graph-construction interventions.

**Focal loss failure.** Despite theoretical motivation for handling imbalanced data, focal loss degraded DGraphFin AP by 8.1%. The mechanism that helps on Elliptic++ TX (concentrating gradient on hard positives in well-connected neighborhoods) backfires when neighborhoods are sparse and positive signal is weak.

**Attention mechanism incompatibility.** The attention-based TR-GNN layer (I08) passed confirm stage individually but failed in cumulative combination with reverse edges. The doubled edge set appears to dilute attention weights, suggesting the attention formulation needs redesign for bidirectional graphs.

**Transductive evaluation blur.** Full-graph transductive evaluation on static snapshots may blur temporal signal, as the model can propagate information across edges that would not exist at prediction time in a streaming deployment. This concern motivated testing a causal evaluation mode (I07), which did not materially improve AP in this setup. These temporal results should therefore be read as split-aware transductive performance, not as a direct estimate of streaming deployment behavior.

### 4.4 Limitations and Future Work

The OAT protocol tests first-order effects and greedy pairwise interactions but cannot explore the full combinatorial space; higher-order interactions remain untested. Factorial or Bayesian optimization could uncover synergistic combinations. All experiments use static graph snapshots; streaming evaluation with online edge arrival would better reflect deployment. The attention mechanism needs redesign to handle reverse edges effectively. Only two dataset families were evaluated; generalization to other fraud benchmarks (YelpChi, Amazon) is not established.

### 4.5 Ethical Considerations

At DGraphFin's 1.3% fraud prevalence, even our best model (AP 0.056) produces substantial false positives at any useful recall level. Deployment requires human-in-the-loop review, not automated action. Both datasets use anonymized data with no personal identifiers [10], but labels reflect historical enforcement decisions that may embed existing biases. Any deployment should monitor for disparate impact using external metadata not available in these research datasets.

The practical takeaway is narrow but concrete: on difficult financial graphs, effort spent on graph construction and message passing can yield larger gains than effort spent only on reweighting the loss. For a practitioner, that means improving the transaction graph itself may be a better use of time than tuning another imbalance loss.

---

## 5. Conclusion

This study finds that graph structure is the primary driver of fraud detection performance in our experiments, and that the largest DGraphFin gains came from graph-construction interventions rather than loss-side adjustments. The baseline comparison across five model families showed TR-GNN achieving the highest AP on Elliptic++ TX (0.5255), while all models struggled on DGraphFin (best baseline AP 0.0400). The OAT optimization study identified reverse edges + sum aggregation as the strongest tested combination, improving TR-GNN AP on DGraphFin from 0.0390 to 0.0561 (+43.8% official) and from 0.0293 to 0.0440 (+50.2% temporal), with similar gains appearing in the standard pipeline and with improvements also observed for the other graph models.

In class-project terms, the outcome is mixed but positive. We succeeded at improving fraud ranking within the evaluated transductive setup, especially on DGraphFin, but we did not solve the dataset in an absolute sense and we did not establish strong streaming-style temporal generalization. The contribution is dual: a temporal-relational message-passing architecture with strong ranking results in this study, and a gated OAT methodology that turns experimental findings into documented model updates for this project. Together they provide a clear record of how the final DGraphFin preset was chosen and validated.

---

## References

[1] Weber, M., et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. KDD Workshop on Anomaly Detection in Finance.

[2] Bellei, C., et al. (2024). Elliptic2: A Dataset for Financial Network Analysis. NeurIPS Datasets and Benchmarks Track.

[3] Huang, Y., et al. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. NeurIPS Datasets and Benchmarks Track.

[4] Schlichtkrull, M., et al. (2018). Modeling Relational Data with Graph Convolutional Networks. ESWC.

[5] Hamilton, W. L., Ying, R., and Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. NeurIPS.

[6] Kipf, T. N., and Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.

[7] Rossi, E., et al. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. ICML Workshop on Graph Representation Learning.

[8] Xu, D., et al. (2020). Inductive Representation Learning on Temporal Graphs. ICLR.

[9] Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. ICCV.

[10] Gebru, T., et al. (2021). Datasheets for Datasets. Communications of the ACM.

[11] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS.

[12] Fey, M., and Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop.

[13] Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.

---

## Appendix

- **Full report:** See `docs/final_report.md` for extended tables (28 tables), per-seed breakdowns, and complete figure gallery (~50 figures).

- **GitHub repository:** [https://github.com/gustavorubim/CS7643-trgraph-project.git](https://github.com/gustavorubim/CS7643-trgraph-project.git)

