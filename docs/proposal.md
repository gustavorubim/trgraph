# Temporal-Relational Graph Neural Networks for Financial Fraud Detection

## Abstract

Detecting fraudulent transactions in financial networks is a critical challenge characterized by severe class imbalance, partial labels, and evolving adversarial behavior. We propose TR-GNN, a Temporal-Relational Graph Neural Network that jointly encodes edge relation types and temporal information through learned embeddings, combined with mean aggregation and residual updates. We evaluate TR-GNN against a hierarchy of baselines (MLP, GraphSAGE, R-GCN) on two large-scale financial datasets -- Elliptic++ (Bitcoin transactions and wallets) and DGraphFin (a multi-relation financial graph) -- across four dataset configurations. Through systematic ablation studies, we aim to quantify the individual and combined contributions of relational and temporal awareness to fraud detection performance.

---

## 1. Introduction

Financial fraud costs the global economy hundreds of billions of dollars annually. Detecting fraudulent transactions is fundamentally a needle-in-a-haystack problem: the vast majority of transactions are legitimate, and fraudsters continuously adapt their tactics. We frame this as binary node classification on financial transaction graphs, where the goal is to label each node (transaction or account) as licit (class 0) or illicit (class 1), given that most nodes are unlabeled.

Graph neural networks (GNNs) have emerged as a natural tool for this task because financial transactions form networks -- money flows between accounts, and fraudulent behavior often involves coordinated patterns across multiple hops. However, existing GNN approaches for fraud detection typically ignore two important signals: (1) the *type* of relationship between entities (e.g., different transaction channels or edge semantics), and (2) the *temporal ordering* of interactions. Our work addresses both gaps through a unified architecture.

This project evaluates four models of increasing complexity on two benchmark datasets spanning four configurations, producing a 4x4 experiment matrix with ablation studies to isolate the contribution of each architectural component.

---

## 2. Background & Related Work

**Rule-based anti-money laundering (AML).** Traditional fraud detection relies on manually crafted rules and thresholds (e.g., flagging transactions above a dollar amount). These systems suffer from high false-positive rates and cannot adapt to novel fraud patterns without manual rule updates.

**Tabular machine learning.** Gradient-boosted trees and random forests operating on hand-crafted node features represent a strong non-graph baseline. However, they discard the structural information encoded in transaction networks.

**Static GNNs.** Graph Convolutional Networks (GCN; Kipf & Welling 2017) and GraphSAGE (Hamilton et al. 2017) propagate information across the graph but treat all edges identically and ignore temporal dynamics. Weber et al. (2019) applied GCN and GraphSAGE to the original Elliptic dataset, establishing the first GNN baselines for Bitcoin fraud detection.

**Relational GNNs.** Relational Graph Convolutional Networks (R-GCN; Schlichtkrull et al. 2018) learn separate transformation matrices per edge type with basis decomposition for parameter efficiency. R-GCN captures relational heterogeneity but remains temporally unaware.

**Temporal GNNs.** Temporal Graph Networks (TGN; Rossi et al. 2020) and Temporal Graph Attention Networks (TGAT; Xu et al. 2020) model the evolution of node representations over time using continuous-time encodings and memory modules. These methods are designed for dynamic link prediction and have not been systematically evaluated for fraud node classification with relation-type awareness.

**Gap.** No prior work combines both relation-type embeddings and temporal encodings for fraud node classification with a systematic ablation study isolating each component's contribution. Our TR-GNN model and evaluation framework address this gap.

---

## 3. Motivation

Financial crime imposes enormous costs on society. Global financial institutions spend an estimated $214 billion annually on compliance operations, yet current systems still miss a substantial fraction of illicit activity while generating excessive false alerts.

**Who benefits:**
- **Financial institutions** reduce compliance costs and false-positive analyst workload through more accurate automated screening.
- **Regulators** gain better oversight tools as transaction networks grow in complexity.
- **Cryptocurrency exchanges** need graph-based detection as blockchain transactions are inherently network-structured.

**Why Recall@K matters.** In practice, fraud detection systems produce ranked lists for human analysts to review. The key operational metric is how many true fraudulent accounts appear in the top-K flagged cases. Improving Recall@100 or Recall@1000 directly translates to catching more fraud within a fixed analyst budget.

**Academic contribution.** This work provides (1) a clean ablation framework that isolates the value of relational vs. temporal awareness, (2) evaluation on both homogeneous and heterogeneous financial graphs at different scales, and (3) reproducible baselines with open-source code.

---

## 4. Data

We evaluate on two public financial graph datasets across four configurations, chosen for their complementary properties: Elliptic++ provides homogeneous Bitcoin graphs at moderate scale with natural temporal structure, while DGraphFin offers a large-scale heterogeneous financial graph with 11 relation types and continuous timestamps.

### 4.1 Dataset Overview

| Property | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|----------|:---:|:---:|:---:|:---:|
| Nodes | 203,769 | 1,268,260 | 3,700,550 | 3,700,550 |
| Edges | 234,355 | 2,868,964 | 4,300,999 | 4,300,999 |
| Features / node | 182 | 55 | 17 | 17 |
| Edge types | 1 | 1 | 11 | 11 |
| Time steps | 49 | 1 | 100 (binned) | 100 (binned) |
| Normal (class 0) | 42,019 (90.2%) | 338,871 (92.2%) | 1,210,092 (98.7%) | 1,210,092 (98.7%) |
| Fraud (class 1) | 4,545 (9.8%) | 28,601 (7.8%) | 15,509 (1.3%) | 15,509 (1.3%) |
| Unknown (excluded) | 157,205 | 900,788 | 2,474,949 | 2,474,949 |
| Split strategy | Temporal | Stratified random | Official masks | Temporal |

### 4.2 Elliptic++ — Transaction View

Each node represents a Bitcoin transaction. The dataset consists of three CSV files:

**`txs_features.csv`** (203,769 rows x 184 columns): Contains a unique `txId`, an integer `Time step` (1--49, each covering a two-week period), 93 local features derived from the transaction itself (input/output counts, fee, volume statistics), 72 aggregate features computed from the 1-hop neighborhood (mean, std, min, max of local features across neighbors), and 17 higher-order derived features. All features are pre-normalized; NaN values are filled with 0.

**`txs_classes.csv`** (203,769 rows x 2 columns): Maps each `txId` to a class label: 1=illicit, 2=licit, 3=unknown. We remap to: 1->illicit(1), 2->licit(0), 3->unknown(-1). Unknown nodes are excluded from loss and metrics but participate in message passing.

**`txs_edgelist.csv`** (234,355 rows x 2 columns): Directed edges (`txId1` -> `txId2`) representing Bitcoin payment flows where transaction B spends an output of transaction A.

**Split:** Temporal -- train on time steps 1-34, validate on 35-41, test on 42-49. This mirrors real-world deployment where models must generalize to future time periods.

### 4.3 Elliptic++ — Address (Wallet) View

Each node represents a Bitcoin wallet. The dataset aggregates transaction-level data to the wallet level:

**`wallets_features.csv`** (1,268,260 rows x 57 columns): Contains a wallet `address`, `Time step`, and 55 interpretable behavioral features including: transaction counts (`num_txs_as_sender`, `num_txs_as_receiver`, `total_txs`), activity timing (`first_block_appeared_in`, `last_block_appeared_in`, `lifetime_in_blocks`), and financial statistics (`btc_transacted_total/min/max/mean/median`, `btc_sent_*`, `btc_received_*`, `fees_*`).

**`wallets_classes.csv`** (1,268,260 rows x 2 columns): Same labeling scheme as transactions.

**`AddrAddr_edgelist.csv`** (2,868,964 rows x 2 columns): Wallet-to-wallet edges (`input_address` -> `output_address`) representing payment flows.

**Split:** Random stratified (70/15/15) on labeled nodes, since addresses lack natural temporal ordering.

### 4.4 DGraphFin

DGraphFin is a large-scale financial graph provided as a NumPy `.npz` archive:

- **`x`** (3,700,550 x 17, float64): 17 anonymized account features (values range -1.0 to 1313.0).
- **`y`** (3,700,550, int64): Labels -- 0=normal (1.21M), 1=fraud (15.5K), 2-3=background/unlabeled (2.47M). We remap 2-3 to unknown(-1). The labeled fraud rate is 1.3%.
- **`edge_index`** (4,300,999 x 2, int64): Directed edges between accounts.
- **`edge_type`** (4,300,999, int64): 11 distinct relation types (values 1--11) representing different financial interaction channels. Type 5 is most common (37.3%), type 7 rarest (0.4%).
- **`edge_timestamp`** (4,300,999, int64): Discrete timestamps (values 1--821). We normalize and bucket into 100 bins.
- **`train_mask`/`valid_mask`/`test_mask`**: Official split indices (857K/184K/184K nodes).

**Two split strategies:**
- **Official:** Uses the provided masks directly.
- **Temporal:** Splits by each node's latest edge timestamp (70/15/15 by time range).

### 4.5 Preprocessing

- **NaN handling:** All NaN features replaced with 0 (Elliptic++).
- **Timestamp bucketing:** DGraphFin timestamps normalized to [0, 1] and discretized into 100 bins via `bin = clamp(int(normalized * 99), 0, 99)`.
- **Time step indexing:** Elliptic++ 1-indexed time steps (1--49) converted to 0-indexed (0--48) for embedding compatibility.
- **Edge type indexing:** DGraphFin edge types shifted to 0-based indexing.
- **Label exclusion:** Nodes with label -1 excluded from loss and metric computation but participate in message passing.

---

## 5. Approach

We evaluate a hierarchy of four models, each adding one capability over the previous:

### 5.1 Model Hierarchy

1. **MLP (no graph structure):** Two fully-connected layers (`in_dim -> 128 -> 2`) with ReLU and dropout (0.3). Serves as the non-graph baseline.

2. **GraphSAGE (graph, no relations, no time):** Two SAGEConv layers with LayerNorm, ReLU, and dropout. Leverages graph structure but treats all edges identically and ignores temporal information.

3. **R-GCN (graph + relations, no time):** Two RGCNConv layers with basis decomposition (`num_bases = min(num_relations, 4)`), LayerNorm, ReLU, and dropout. Captures relational heterogeneity. On homogeneous graphs (Elliptic++, 1 relation type), R-GCN degenerates to standard GCN -- this is intentional and serves as a controlled comparison.

4. **TR-GNN (graph + relations + time):** Our proposed model, described in detail below.

### 5.2 TR-GNN Architecture

TR-GNN consists of learned embedding layers, stacked TRGNNConv message-passing layers, and a classification head.

**Embedding layers:**
- Relation embedding: `Embedding(num_relations, 32)` -- maps each edge type to a 32-dimensional learned vector.
- Time embedding: `Embedding(num_time_steps, 32)` -- maps each discretized timestamp bin to a 32-dimensional learned vector.

**TRGNNConv layer** (applied twice, i.e., `num_layers=2`):

*Message function:*
For each edge (j -> i) with relation type r and timestamp t:
```
m_ji = MessageMLP( [h_j || e_rel(r) || e_time(t)] )
```
where `||` denotes concatenation and MessageMLP is a two-layer MLP:
```
Linear(in_dim + 32 + 32, hidden_dim) -> ReLU -> Linear(hidden_dim, hidden_dim)
```

*Aggregation:*
```
agg_i = Mean( {m_ji : j in N(i)} )
```
Mean aggregation is chosen over sum because node degrees in fraud graphs are highly variable -- high-degree nodes would otherwise dominate the representation under sum aggregation.

*Update with residual connection:*
```
h_i' = LayerNorm( residual(h_i) + UpdateMLP(agg_i) )
```
where `UpdateMLP: Linear(hidden_dim, hidden_dim) -> ReLU -> Linear(hidden_dim, hidden_dim)` and `residual` is a learned projection `Linear(in_dim, hidden_dim)` if dimensions differ, otherwise identity.

**Classification head:** `Linear(128, 2)` producing logits for the two classes.

**Ablation toggles:** TR-GNN supports `use_relation=False` (zeroes out relation embeddings) and `use_time=False` (zeroes out time embeddings), enabling systematic ablation.

### 5.3 Loss Functions

**Weighted cross-entropy (default):** Class weights are computed as inverse frequency on labeled nodes: `w_c = N_labeled / (2 * N_c)`. This addresses class imbalance by up-weighting the minority illicit class.

**Focal loss (optional):** `FL(p_t) = alpha * (1 - p_t)^gamma * CE(p_t)` with alpha=0.25, gamma=2.0. Down-weights well-classified examples to focus learning on hard cases.

Both losses mask out unlabeled nodes (y = -1) during computation.

### 5.4 Training Details

- **Optimizer:** Adam with lr=0.001, weight_decay=1e-4
- **Epochs:** Up to 200 with early stopping (patience=20) on validation Average Precision
- **Mini-batch training:** NeighborLoader with fanout [15, 10] (sample 15 first-hop and 10 second-hop neighbors), batch size 1024. MLP uses full-batch training.
- **F1 threshold tuning:** After training, the F1-maximizing threshold is found via grid search on the validation set over [0.1, 0.85].
- **Device:** Automatic detection (CUDA if available, else CPU)
- **Framework:** PyTorch + PyTorch Geometric (PyG)
- **Reproducibility:** All random seeds fixed (Python, NumPy, PyTorch, CUDA). Default seed 42; final results averaged over seeds {42, 123, 456}.

### 5.5 Why This Design

The combination of relation embeddings and time embeddings in the message function allows TR-GNN to learn edge-type-specific and time-dependent message transformations. The mean aggregation is robust to degree variance, which is particularly important in fraud graphs where fraudulent nodes may have artificially inflated or suppressed connectivity. LayerNorm and residual connections stabilize training on imbalanced data.

Learned embeddings over bucketed timestamps (rather than continuous sinusoidal encodings) are chosen because (1) Elliptic++ has only 49 discrete time steps, making continuous encoding unnecessary, and (2) bucketing DGraphFin timestamps into 100 bins preserves sufficient temporal resolution while enabling shared parameters within each bin.

---

## 6. Anticipated Problems

1. **Class imbalance.** Illicit nodes comprise only 7.8-9.8% of labeled nodes in Elliptic++. Weighted cross-entropy and focal loss are our primary mitigations. We will compare both loss functions in the ablation study.

2. **Partial labels.** 77-71% of nodes in Elliptic++ are unlabeled. All unlabeled nodes (y=-1) are excluded from loss computation and metric evaluation. The model still propagates information through unlabeled nodes during message passing.

3. **Temporal distribution shift.** The temporal split in Elliptic++ TX means the test set covers future time steps that may exhibit different fraud patterns. This is a realistic evaluation setting but may reduce absolute performance. We compare temporal vs. random splits to quantify this effect.

4. **Scalability.** DGraphFin has 3.7M nodes and 4.3M edges. Full-batch training is infeasible. Neighbor sampling with NeighborLoader (fanout [15, 10], batch 1024) makes training tractable at the cost of some information loss from sampling.

5. **Oversmoothing.** With 2 GNN layers, each node aggregates information from a 2-hop neighborhood. Deeper networks risk oversmoothing where node representations converge. We limit depth to 2 layers and use residual connections and LayerNorm to preserve node identity.

---

## 7. Planned Experiments

### 7.1 Metrics

| Metric | Description | Why |
|--------|-------------|-----|
| **AUROC** | Area under ROC curve | Threshold-independent ranking quality |
| **AP** | Average Precision (area under PR curve) | Better than AUROC under class imbalance |
| **F1** | F1 score at tuned threshold | Balanced precision-recall at operating point |
| **Recall@100** | Fraction of illicit nodes in top 100 predictions | Operational metric for analyst review |
| **Recall@1000** | Fraction of illicit nodes in top 1000 predictions | Operational metric at larger budget |

### 7.2 Main Experiment Matrix

| Model | Elliptic TX | Elliptic Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|-------|:-----------:|:-------------:|:--------------------:|:--------------------:|
| MLP | x | x | x | x |
| GraphSAGE | x | x | x | x |
| R-GCN | x | x | x | x |
| TR-GNN | x | x | x | x |

Each cell reports AUROC, AP, F1, Recall@100, Recall@1000 as mean +/- std over 3 seeds.

### 7.3 Ablation Study

We ablate TR-GNN components on each dataset configuration:

| Variant | use_relation | use_time | Loss | Notes |
|---------|:------------:|:--------:|------|-------|
| TR-GNN (full) | Yes | Yes | Weighted CE | Complete model |
| No relation | No | Yes | Weighted CE | Temporal-only |
| No time | Yes | No | Weighted CE | Relation-only |
| No relation, no time | No | No | Weighted CE | Plain mean-agg GNN |
| Focal loss | Yes | Yes | Focal | Alternative loss |
| Focal, no relation | No | Yes | Focal | -- |
| Focal, no time | Yes | No | Focal | -- |
| Focal, no rel/time | No | No | Focal | -- |
| Sum aggregation | Yes | Yes | Weighted CE | Sum vs. mean |

### 7.4 Planned Visualizations

- Training loss and validation AP curves per model/dataset
- ROC and Precision-Recall curves for all models on each dataset
- Ablation bar charts showing delta-AP from removing components
- Confusion matrices at the tuned F1 threshold
- t-SNE of learned node embeddings colored by label
- TensorBoard experiment dashboard

---

## 8. Team Contributions

| Member | Contribution |
|--------|-------------|
| Gustavo Rubim (solo) | All components: dataset loaders, model implementations, training infrastructure, experiment design, evaluation, writing |

---

## 9. References

1. Weber, M., et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD Workshop on Anomaly Detection in Finance*.
2. Bellei, C., et al. (2024). Elliptic2: A Dataset for Financial Network Analysis. *NeurIPS Datasets and Benchmarks*.
3. Huang, Y., et al. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. *NeurIPS Datasets and Benchmarks*.
4. Schlichtkrull, M., et al. (2018). Modeling Relational Data with Graph Convolutional Networks. *ESWC*.
5. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *NeurIPS*.
6. Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR*.
7. Rossi, E., et al. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. *ICML Workshop on Graph Representation Learning*.
8. Xu, D., et al. (2020). Inductive Representation Learning on Temporal Graphs. *ICLR*.
9. Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. *ICCV*.
10. Gebru, T., et al. (2021). Datasheets for Datasets. *Communications of the ACM*.
11. Fey, M., & Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*.
