# Temporal-Relational Graph Neural Networks for Financial Fraud Detection

**Gustavo Rubim**
**Michael Keading**

Georgia Institute of Technology CS 7643 Deep Learning, Spring 2026

---

## Abstract

Detecting fraudulent transactions in financial networks is a critical challenge characterized by severe class imbalance, partial labels, and evolving adversarial behavior. Existing graph neural networks for fraud detection typically ignore either the heterogeneity of edge relations or the temporal ordering of interactions. We propose TR-GNN, a Temporal-Relational Graph Neural Network that jointly encodes edge relation types and temporal information through learned embeddings, combined with mean aggregation and residual updates. We evaluate TR-GNN against a hierarchy of baselines — a shallow MLP, a parameter-matched deep MLP, GraphSAGE, and R-GCN — on two large-scale financial datasets (Elliptic++ and DGraphFin) across four dataset configurations, producing a 5×4 experiment matrix. Main results are reported as mean +/- std over 3 seeds (42, 123, 456). On Elliptic++ TX, TR-GNN achieves the best AUROC/AP (0.8856 +/- 0.0036 / 0.5255 +/- 0.0042), improving over the strongest AP baseline (R-GCN) by +1.4 AP points on average. On Elliptic++ Addr, TR-GNN has the best AP/F1 (0.4311 +/- 0.0163 / 0.4671 +/- 0.0019), while R-GCN has the best AUROC (0.9038 +/- 0.0008). On DGraphFin, all models struggle with very low AP (0.017–0.040); R-GCN achieves the best AP on the official split (0.0400 +/- 0.0009), while GraphSAGE performs best on the temporal split (AP 0.0312 +/- 0.0001). Single-seed ablations (seed 42) show mixed effects of relation/time embeddings on Elliptic++ TX and minimal impact on DGraphFin.

---

## 1. Introduction

Financial fraud costs the global economy hundreds of billions of dollars annually. Detecting fraudulent transactions is fundamentally a needle-in-a-haystack problem: the vast majority of transactions are legitimate, and fraudsters continuously adapt their tactics to evade detection. Global financial institutions spend an estimated $214 billion annually on compliance operations [1], yet current systems still miss a substantial fraction of illicit activity while generating excessive false alerts that overwhelm human analysts.

We frame fraud detection as binary node classification on financial transaction graphs, where the goal is to label each node (a transaction or account) as licit (class 0) or illicit (class 1). This formulation is natural because financial transactions form networks — money flows between accounts, and fraudulent behavior often involves coordinated patterns spanning multiple hops in the graph. However, real financial graphs exhibit two properties that standard GNNs fail to exploit: (1) edges carry different *relation types* encoding distinct transaction channels or semantic relationships, and (2) interactions are *temporally ordered*, with fraud patterns evolving over time.

Our contribution is threefold. First, we introduce TR-GNN, a message-passing neural network that jointly encodes relation types and discretized timestamps through learned embeddings within the message function. Second, we conduct a systematic evaluation across two benchmark datasets (Elliptic++ and DGraphFin) in four configurations, comparing five models: shallow MLP, deep MLP, GraphSAGE, R-GCN, and TR-GNN. Third, we perform a 14-variant ablation sweep (with a focused 9-variant subset emphasized in Tables 4-5) to isolate the contribution of architectural components — relation embeddings, time embeddings, network depth, and neighborhood sampling strategy.

The remainder of this paper is organized as follows. Section 2 reviews related work. Section 3 describes the datasets in detail, including their structure, data fields, and preprocessing. Section 4 details our approach. Section 5 presents experiments and results. Section 6 discusses findings and deep learning design choices. Section 7 concludes.

---

## 2. Related Work

**Rule-based anti-money laundering.** Traditional fraud detection relies on manually crafted rules and thresholds (e.g., flagging transactions above a dollar amount or involving sanctioned entities). These systems suffer from high false-positive rates and cannot adapt to novel fraud patterns without manual rule updates [1].

**Tabular machine learning.** Gradient-boosted trees and random forests operating on hand-crafted node features represent a strong non-graph baseline. However, they discard the structural information encoded in transaction networks and require extensive feature engineering to capture multi-hop neighborhood patterns.

**Static GNNs.** Graph Convolutional Networks (GCN) [6] and GraphSAGE [5] propagate information across the graph through learned neighborhood aggregation but treat all edges identically and ignore temporal dynamics. Weber et al. [2] applied GCN and GraphSAGE to the original Elliptic dataset, establishing the first GNN baselines for Bitcoin fraud detection and demonstrating that graph structure improves classification over feature-only methods.

**Relational GNNs.** Relational Graph Convolutional Networks (R-GCN) [4] learn separate transformation matrices per edge type with basis decomposition for parameter efficiency. R-GCN captures relational heterogeneity but remains temporally unaware. On graphs with a single relation type, R-GCN reduces to standard GCN.

**Temporal GNNs.** Temporal Graph Networks (TGN) [7] and Temporal Graph Attention Networks (TGAT) [8] model the evolution of node representations over time using continuous-time encodings and memory modules. These methods were designed for dynamic link prediction and have not been systematically evaluated for fraud node classification with simultaneous relation-type awareness.

**Gap.** No prior work combines both relation-type embeddings and temporal encodings for fraud node classification with a systematic ablation study isolating each component's contribution. Our TR-GNN model and evaluation framework address this gap.

---

## 3. Data

We evaluate on two public financial graph datasets across four configurations, chosen for their complementary properties: Elliptic++ provides homogeneous graphs at moderate scale with natural temporal structure, while DGraphFin offers a large-scale heterogeneous graph with 11 relation types and continuous timestamps.

### 3.1 Dataset Overview

**Table 1: Dataset statistics for all four configurations.**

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
| Split strategy | Temporal | Random stratified | Official masks | Temporal |

### 3.2 Elliptic++ Dataset

Elliptic++ [2] is an extension of the original Elliptic dataset, providing two complementary views of the Bitcoin blockchain: a transaction-level graph and an address (wallet)-level graph. The dataset covers 49 discrete time steps, each corresponding to approximately a two-week period of blockchain activity.

#### 3.2.1 Transaction View — Data Files

The transaction view consists of three CSV files:

**`txs_features.csv`** — Node feature matrix (203,769 rows × 184 columns):

| Column | Description |
|--------|-------------|
| `txId` | Unique transaction identifier (integer hash) |
| `Time step` | Integer time step (1–49), representing the two-week period |
| `Local_feature_1` ... `Local_feature_93` | 93 local features computed from the transaction itself: number of inputs/outputs, transaction fee, output volume, aggregated statistics of input/output values. These are derived directly from blockchain transaction data. |
| `Aggregate_feature_1` ... `Aggregate_feature_72` | 72 aggregate features computed from the 1-hop neighborhood: statistics (mean, std, min, max, etc.) of the local features across neighboring transactions. These capture the local graph context. |
| Additional features (17 columns) | Higher-order statistics and derived features |

All features are pre-normalized by the dataset authors. NaN values (present in some features for early time steps where neighborhood statistics are undefined) are replaced with 0 during preprocessing.

**`txs_classes.csv`** — Labels (203,769 rows × 2 columns):

| Column | Values | Description |
|--------|--------|-------------|
| `txId` | Integer | Transaction identifier matching txs_features.csv |
| `class` | 1 = illicit, 2 = licit, 3 = unknown | Original Elliptic labeling scheme. We remap to: 1→illicit(1), 2→licit(0), 3→unknown(−1). Unknown nodes are excluded from loss and metrics but participate in message passing. |

**`txs_edgelist.csv`** — Edges (234,355 rows × 2 columns):

| Column | Description |
|--------|-------------|
| `txId1` | Source transaction identifier |
| `txId2` | Destination transaction identifier |

Edges represent Bitcoin payment flows: an edge (A→B) means transaction B spends an output of transaction A. This is a directed graph, and we keep the directed edges as provided (no bidirectional augmentation).

**Temporal split:** Training on time steps 1–34, validation on 35–41, test on 42–49. This mirrors real-world deployment where models must generalize to future time periods with potentially novel fraud patterns.

#### 3.2.2 Address (Wallet) View — Data Files

The address view aggregates transaction-level data to the wallet level:

**`wallets_features.csv`** — Node feature matrix (1,268,260 rows × 57 columns):

| Column | Description |
|--------|-------------|
| `address` | Bitcoin wallet address (string) |
| `Time step` | Time step of first appearance (not always meaningful for addresses spanning multiple periods) |
| `num_txs_as_sender` | Number of transactions where this wallet was a sender |
| `num_txs_as_receiver` | Number of transactions where this wallet was a receiver |
| `first_block_appeared_in` | Blockchain block number of first activity |
| `last_block_appeared_in` | Blockchain block number of last activity |
| `lifetime_in_blocks` | Duration of activity in blockchain blocks |
| `total_txs` | Total number of transactions involving this wallet |
| `btc_transacted_total/min/max/mean/median` | BTC volume statistics (sent + received) |
| `btc_sent_total/min/max/mean/median` | BTC sent statistics |
| `btc_received_total/min/max/mean/median` | BTC received statistics |
| `fees_total/min/max/mean/median` | Transaction fee statistics |
| Additional columns | Block timing and activity pattern features |

These 55 numeric features (excluding address and time step) capture the behavioral profile of each wallet. Unlike transaction features, these are interpretable and domain-meaningful.

**`wallets_classes.csv`** — Labels (1,268,260 rows × 2 columns), same labeling scheme as transactions.

**`AddrAddr_edgelist.csv`** — Edges (2,868,964 rows × 2 columns):

| Column | Description |
|--------|-------------|
| `input_address` | Source wallet address |
| `output_address` | Destination wallet address |

Edges represent wallet-to-wallet payment flows (at least one transaction between the two wallets). Since wallets lack natural temporal ordering, we use a random split (70/15/15) on labeled nodes.

### 3.3 DGraphFin Dataset

DGraphFin [3] is a large-scale directed graph from a real-world financial platform. It represents financial accounts as nodes and various types of relationships between them as typed edges. The dataset is provided as a single NumPy `.npz` archive containing:

**`x`** — Node feature matrix (3,700,550 × 17, float64):

17 anonymized features per node representing account attributes. Features are pre-processed by the dataset authors and include both categorical (encoded as numeric) and continuous attributes. Feature values range from −1.0 to 1313.0, suggesting a mix of normalized and raw features. The specific meaning of each feature is not disclosed for privacy reasons.

**`y`** — Labels (3,700,550, int64):

| Value | Meaning | Count | Percentage |
|-------|---------|-------|------------|
| 0 | Normal account | 1,210,092 | 32.7% |
| 1 | Fraudulent account | 15,509 | 0.4% |
| 2 | Background (unlabeled) | 1,620,851 | 43.8% |
| 3 | Background (unlabeled) | 854,098 | 23.1% |

We remap: 0→normal(0), 1→fraud(1), 2–3→unknown(−1). The labeled fraud rate among known-label nodes is 1.3% — significantly more imbalanced than Elliptic++.

**`edge_index`** — Edge list (4,300,999 × 2, int64): source and destination node indices.

**`edge_type`** — Edge relation types (4,300,999, int64): values 1–11 representing 11 distinct relationship types between accounts. The specific semantics are anonymized but represent different financial interaction channels. Distribution:

| Edge Type | Count | Percentage |
|-----------|-------|------------|
| 5 | 1,604,218 | 37.3% |
| 4 | 911,655 | 21.2% |
| 6 | 645,389 | 15.0% |
| 1 | 362,904 | 8.4% |
| 10 | 262,515 | 6.1% |
| 3 | 149,977 | 3.5% |
| 9 | 125,026 | 2.9% |
| 11 | 87,674 | 2.0% |
| 8 | 84,338 | 2.0% |
| 2 | 51,421 | 1.2% |
| 7 | 15,882 | 0.4% |

**`edge_timestamp`** — Edge timestamps (4,300,999, int64): integer-valued time units. We min–max normalize timestamps to [0, 1] using the observed range in the dataset, then bucket into 100 bins via `bin = clamp(floor(normalized × (B−1)), 0, B−1)` with B = 100.

**`train_mask` / `valid_mask` / `test_mask`** — Official split indices (857,899 / 183,862 / 183,840 node indices). These define the official train/validation/test partition on labeled nodes.

**Two split strategies:**

- **Official split:** Uses the provided masks directly, restricted to labeled nodes (y ∈ {0, 1}).
- **Temporal split:** Computes each node's latest edge timestamp, then splits by time range: train (first 70%), validation (next 15%), test (final 15%). This evaluates temporal generalization.

### 3.4 Preprocessing Summary

| Step | Elliptic++ | DGraphFin |
|------|-----------|-----------|
| NaN handling | Replace with 0 | N/A (no NaNs) |
| Label remapping | 1→illicit(1), 2→licit(0), 3→unknown(−1) | 0→normal(0), 1→fraud(1), 2–3→unknown(−1) |
| Time indexing | Subtract 1 for 0-based embedding indices (0–48) | Normalize to [0,1], bucket into 100 bins (0–99) |
| Edge type indexing | Single type (all 0) | Shift to 0-based (0–10) |
| Unknown labels | Excluded from loss and metrics; participate in message passing | Same |

---

## 4. Approach

We evaluate a hierarchy of four graph-aware models and add a deep MLP baseline, enabling controlled comparison of architectural components and parameter-matched feature-only performance.

### 4.1 Model Hierarchy

![Figure 1: Model architecture comparison. Each model adds one capability over the previous: MLP uses only node features, GraphSAGE adds neighborhood aggregation, R-GCN adds per-relation transformations, and TR-GNN adds temporal and relational embeddings in the message function.](figures/model_architectures.png)

**Table: Model capability comparison.**

| Model | Graph structure | Relation types | Temporal info |
|-------|:---:|:---:|:---:|
| MLP | — | — | — |
| Deep MLP | — | — | — |
| GraphSAGE | ✓ | — | — |
| R-GCN | ✓ | ✓ | — |
| TR-GNN | ✓ | ✓ | ✓ |

Figure 1 highlights the graph-aware hierarchy; the deep MLP is a feature-only baseline and is not shown in the architecture figure.

**MLP (no graph structure).** Two fully-connected layers (in_dim → 128 → 2) with ReLU activation and dropout (p = 0.3). This baseline uses only node features, ignoring all graph structure, and establishes the floor for graph-based improvements.

**Deep MLP (parameter-matched, no graph structure).** Two hidden layers of width 256 with LayerNorm, ReLU, and dropout (p = 0.3), followed by a linear classifier. This baseline matches the parameter scale of graph models while still using only node features.

**GraphSAGE (graph, no relations, no time).** Two SAGEConv [5] layers with mean aggregation, LayerNorm, ReLU, and dropout (p = 0.3), followed by a linear classifier. GraphSAGE leverages graph structure through neighborhood aggregation but treats all edges identically.

**R-GCN (graph + relations, no time).** Two RGCNConv [4] layers with basis decomposition (num_bases = min(R, 4), where R is the number of relation types), LayerNorm, ReLU, and dropout (p = 0.3). R-GCN learns separate transformation weights per edge type. On the homogeneous Elliptic++ graphs (R = 1), R-GCN degenerates to standard GCN — this is intentional and serves as a controlled comparison point.

**TR-GNN (graph + relations + time).** Our proposed model, described in detail below.

### 4.2 TR-GNN Architecture

TR-GNN consists of learned embedding layers, stacked TRGNNConv message-passing layers, and a classification head.

![Figure 2: Detailed TR-GNN architecture. Node features and neighbor features are combined with edge-type and edge-time embeddings via concatenation, passed through a Message MLP, aggregated with mean pooling, updated with a residual connection and LayerNorm. L=2 layers are stacked before the final classifier.](figures/trgnn_detail.png)

**Embedding layers.** Two embedding tables map discrete edge attributes to dense vectors:
- Relation embedding: Embedding(R, 32) maps each of R edge types to a 32-dimensional learned vector.
- Time embedding: Embedding(T, 32) maps each of T discretized timestamp bins to a 32-dimensional learned vector.

Ablation toggles `use_relation` and `use_time` zero out the respective embeddings when disabled, enabling systematic component removal without changing the architecture.

**TRGNNConv layer.** Each layer performs three steps:

*Message.* For each edge (j → i) with relation type r and timestamp t:

$$m_{ji} = \text{MessageMLP}\bigl(\left[h_j \,\|\, e_{\text{rel}}(r) \,\|\, e_{\text{time}}(t)\right]\bigr)$$

where ∥ denotes concatenation and MessageMLP is a two-layer MLP: Linear(d_in + 32 + 32, d_hidden) → ReLU → Linear(d_hidden, d_hidden).

*Aggregate.* Messages from all neighbors are combined via mean aggregation:

$$a_i = \frac{1}{|\mathcal{N}(i)|} \sum_{j \in \mathcal{N}(i)} m_{ji}$$

Mean aggregation is chosen over sum because node degrees in fraud graphs are highly variable — high-degree nodes would otherwise dominate the representation under sum aggregation.

*Update.* The node representation is updated with a residual connection:

$$h_i^{\prime} = \text{LayerNorm}\bigl(\text{proj}(h_i) + \text{UpdateMLP}(a_i)\bigr)$$

where UpdateMLP is Linear(d_hidden, d_hidden) → ReLU → Linear(d_hidden, d_hidden), and proj is a learned projection Linear(d_in, d_hidden) when dimensions differ, otherwise identity.

Two TRGNNConv layers are stacked (num_layers = 2), giving each node a 2-hop receptive field. Dropout (p = 0.3) is applied after each layer. A final Linear(128, 2) classification head produces logits for the two classes.

### 4.3 Loss Functions

**Weighted cross-entropy (default).** Class weights are computed as inverse frequency on labeled training nodes:

$$w_c = \frac{N_{\text{labeled}}}{C \cdot n_c}$$

where C = 2 is the number of classes and n_c is the count of class c. This up-weights the minority illicit class to address the ~10:1 class imbalance in Elliptic++ and ~78:1 in DGraphFin.

**Focal loss (optional).** Following Lin et al. [9]:

$$\text{FL}(p_t) = \alpha\,(1 - p_t)^{\gamma}\,\text{CE}(p_t)$$

with α = 0.25 and γ = 2.0. Focal loss down-weights well-classified examples to focus learning on hard cases near the decision boundary.

Both losses mask out unlabeled nodes (y = −1) during computation.

### 4.4 Training Pipeline

![Figure 3: Training pipeline. Data flows from dataset loading through preprocessing, splitting, neighbor sampling, forward pass, loss computation, and backpropagation. Early stopping monitors validation AP with patience=20. After convergence, threshold tuning and final evaluation are performed.](figures/training_pipeline.png)

All models are trained with the Adam optimizer (lr = 10⁻³, weight_decay = 10⁻⁴) for up to 200 epochs with early stopping (patience = 20) on validation Average Precision. Graph-based models use mini-batch training with PyG's NeighborLoader (fanout [15, 10], batch size 1024); MLP and Deep MLP use full-batch training. After training, the F1-maximizing classification threshold is found via grid search on the validation set over the range [0.1, 0.85]. All experiments use PyTorch and PyTorch Geometric [11]. Random seeds are fixed across Python, NumPy, PyTorch, and CUDA. Main results are reported as mean +/- std over 3 seeds (42, 123, 456). Unless otherwise noted, ablations are reported for seed 42. Temporal-split experiments are evaluated in a transductive setting (single full graph, supervision/metrics restricted by masks), so future-period structure can still influence message passing.

### 4.5 Design Rationale

Learned embeddings over bucketed timestamps — rather than continuous sinusoidal encodings as in TGN [7] — are chosen because (1) Elliptic++ has only 49 discrete time steps, making continuous encoding unnecessary, and (2) bucketing DGraphFin timestamps into 100 bins preserves sufficient temporal resolution while enabling shared parameters within each bin. The concatenation-based message function allows the model to learn edge-type-specific and time-dependent transformations jointly. LayerNorm and residual connections stabilize training on highly imbalanced data where gradients from the minority class may otherwise be overwhelmed.

---

## 5. Experiments and Results

### 5.1 Experimental Setup

**Metrics.** We report five metrics, each computed only on labeled nodes (y ≥ 0):
- **AUROC**: Area under the ROC curve — threshold-independent ranking quality.
- **AP**: Average Precision (area under the precision-recall curve) — more informative than AUROC under class imbalance.
- **F1**: F1 score at the validation-tuned threshold — balanced precision and recall at an operating point.
- **Recall@100**: Fraction of illicit nodes in the top-100 ranked predictions — operational metric for analyst review.
- **Recall@1000**: Fraction of illicit nodes in the top-1000 ranked predictions — operational metric at a larger review budget.

**Hardware.** Experiments were run on a single NVIDIA GPU with CUDA 12.9 and PyTorch 2.8.

### 5.2 Main Results

**Table 2: Main results (AUROC / AP / F1). Mean +/- std over 3 seeds (42, 123, 456). Best mean per metric in bold.**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.7007 +/- 0.0054 / 0.2140 +/- 0.0112 / 0.3889 +/- 0.0184 | 0.7959 +/- 0.0081 / 0.2291 +/- 0.0059 / 0.4014 +/- 0.0090 | 0.7210 +/- 0.0019 / 0.0268 +/- 0.0001 / 0.0566 +/- 0.0008 | 0.7476 +/- 0.0038 / 0.0173 +/- 0.0002 / 0.0363 +/- 0.0019 |
| Deep MLP | 0.8011 +/- 0.0110 / 0.3726 +/- 0.0707 / 0.3361 +/- 0.0485 | 0.8374 +/- 0.0080 / 0.3586 +/- 0.0389 / 0.3939 +/- 0.0086 | 0.7243 +/- 0.0007 / 0.0271 +/- 0.0002 / 0.0580 +/- 0.0002 | 0.7498 +/- 0.0009 / 0.0172 +/- 0.0001 / 0.0370 +/- 0.0018 |
| GraphSAGE | 0.8675 +/- 0.0037 / 0.5017 +/- 0.0236 / 0.4531 +/- 0.0395 | 0.9034 +/- 0.0004 / 0.4301 +/- 0.0013 / 0.4648 +/- 0.0022 | 0.7596 +/- 0.0012 / 0.0379 +/- 0.0005 / 0.0809 +/- 0.0008 | **0.7965 +/- 0.0004** / **0.0312 +/- 0.0001** / **0.0726 +/- 0.0035** |
| R-GCN | 0.8826 +/- 0.0051 / 0.5119 +/- 0.0192 / **0.4713 +/- 0.0216** | **0.9038 +/- 0.0008** / 0.4286 +/- 0.0022 / 0.4655 +/- 0.0026 | **0.7652 +/- 0.0009** / **0.0400 +/- 0.0009** / **0.0867 +/- 0.0039** | 0.7959 +/- 0.0019 / 0.0308 +/- 0.0007 / 0.0724 +/- 0.0015 |
| TR-GNN | **0.8856 +/- 0.0036** / **0.5255 +/- 0.0042** / 0.4612 +/- 0.0080 | 0.9019 +/- 0.0021 / **0.4311 +/- 0.0163** / **0.4671 +/- 0.0019** | 0.7597 +/- 0.0024 / 0.0390 +/- 0.0004 / 0.0848 +/- 0.0020 | 0.7963 +/- 0.0008 / 0.0293 +/- 0.0004 / 0.0705 +/- 0.0012 |

**Table 3: Recall@K results. Mean +/- std over 3 seeds (42, 123, 456). Best mean per metric in bold.**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.0596 +/- 0.0220 / 0.5098 +/- 0.0020 | 0.0069 +/- 0.0008 / 0.0598 +/- 0.0031 | 0.0023 +/- 0.0002 / 0.0193 +/- 0.0009 | 0.0013 +/- 0.0007 / 0.0157 +/- 0.0018 |
| Deep MLP | 0.1765 +/- 0.0434 / 0.5082 +/- 0.0058 | 0.0035 +/- 0.0035 / **0.1391 +/- 0.0233** | 0.0029 +/- 0.0011 / 0.0192 +/- 0.0007 | 0.0025 +/- 0.0007 / 0.0170 +/- 0.0025 |
| GraphSAGE | 0.2255 +/- 0.0106 / 0.5556 +/- 0.0220 | 0.0227 +/- 0.0006 / 0.1161 +/- 0.0018 | 0.0026 +/- 0.0004 / 0.0334 +/- 0.0025 | 0.0041 +/- 0.0009 / **0.0431 +/- 0.0007** |
| R-GCN | 0.2320 +/- 0.0064 / 0.5507 +/- 0.0141 | **0.0233 +/- 0.0000** / 0.1115 +/- 0.0021 | **0.0039 +/- 0.0011** / **0.0351 +/- 0.0032** | 0.0041 +/- 0.0003 / 0.0365 +/- 0.0012 |
| TR-GNN | **0.2337 +/- 0.0050** / **0.5564 +/- 0.0159** | 0.0204 +/- 0.0019 / 0.1379 +/- 0.0181 | **0.0039 +/- 0.0004** / 0.0343 +/- 0.0007 | **0.0047 +/- 0.0009** / 0.0306 +/- 0.0051 |

**Analysis of main results.** The results reveal four key patterns across the model hierarchy.

*Graph structure provides the largest single improvement.* The transition from MLP to GraphSAGE yields the most dramatic gains across all datasets. On Elliptic++ TX, AP increases from 0.2140 +/- 0.0112 to 0.5017 +/- 0.0236 (+28.8 AP points), and Recall@100 increases from 0.0596 +/- 0.0220 to 0.2255 +/- 0.0106 (+0.166). This confirms that fraud is fundamentally a networked phenomenon: node features alone are insufficient, and neighborhood aggregation captures critical structural patterns.

*Capacity-matched feature baseline.* Deep MLP improves over the shallow MLP (e.g., Elliptic++ TX AP 0.3726 +/- 0.0707 vs 0.2140 +/- 0.0112) but still underperforms graph models. The higher variance across seeds for Deep MLP suggests that adding capacity without structure can be less stable than message passing on these graphs.

*TR-GNN is strongest on Elliptic++ TX for ranking metrics, but not uniformly best elsewhere.* On Elliptic++ TX, TR-GNN achieves the best AUROC/AP and Recall@K (AP 0.5255 +/- 0.0042), improving over the strongest AP baseline (R-GCN AP 0.5119 +/- 0.0192) by +1.4 AP points on average, while R-GCN has the best F1. On Elliptic++ Addr (no temporal ordering, single relation type), TR-GNN has the best AP/F1 (0.4311 +/- 0.0163 / 0.4671 +/- 0.0019), while R-GCN has slightly higher AUROC (0.9038 +/- 0.0008).

*DGraphFin remains the hardest setting where all models struggle.* Despite having multiple relation types, the extreme imbalance yields very low AP in all settings. On the official split, R-GCN achieves the best AP (0.0400 +/- 0.0009). On the temporal split, GraphSAGE performs best (AP 0.0312 +/- 0.0001). Differences between graph architectures are small relative to the effect of class imbalance and split strategy.

### 5.3 Ablation Study

![Figure 4: Ablation study design for the 9-variant subset emphasized in Tables 4-5: component ablations (toggling relation and time embeddings), architecture ablations (varying network depth), and sampling ablations (varying neighborhood fanout). Additional focal-loss and sum-aggregation variants are included in the full 14-run sweep.](figures/ablation_design.png)

We ablate TR-GNN components on Elliptic++ TX and DGraphFin (official split), the two configurations with both temporal structure and the most potential for relational/temporal embeddings to contribute. Ablation results below are reported for seed 42 only; because variants are run sequentially within a single process, small differences should be interpreted as indicative rather than definitive.

**Table 4: Component ablation results (AP / AUROC). Elliptic++ TX and DGraphFin official split.**

| Variant | use_rel | use_time | Elliptic TX AP | Elliptic TX AUROC | DGraphFin AP | DGraphFin AUROC |
|---------|:---:|:---:|:---:|:---:|:---:|:---:|
| TR-GNN (full) | ✓ | ✓ | 0.520 | 0.887 | 0.039 | 0.756 |
| No time | ✓ | — | 0.495 | 0.880 | **0.040** | **0.767** |
| No relation | — | ✓ | 0.506 | 0.877 | 0.038 | 0.761 |
| No both | — | — | **0.521** | **0.891** | 0.038 | 0.759 |

*Component contributions on Elliptic++ TX:* In this seed-42 sweep, disabling only time embeddings (AP 0.520→0.495) or only relation embeddings (0.520→0.506) lowers AP. However, disabling both yields a slight increase (0.521), indicating interaction effects and seed-level variance; this component signal is suggestive, not definitive.

*Component contributions on DGraphFin:* Differences are minimal (AP ~0.038–0.040). The "no time" variant is slightly better than the full model in this sweep, consistent with the idea that at very low fraud rates, additional embedding parameters may not receive enough signal to generalize.

**Table 5: Architecture and sampling ablation results (AP / AUROC) on Elliptic++ TX and DGraphFin (Official).**

| Variant | Elliptic TX AP | Elliptic TX AUROC | DGraphFin AP | DGraphFin AUROC |
|---------|:---:|:---:|:---:|:---:|
| Depth 1 (1-hop) | 0.332 | 0.870 | 0.039 | 0.759 |
| Depth 2 (2-hop, default) | 0.516 | **0.899** | **0.040** | **0.762** |
| Depth 3 (3-hop) | **0.534** | 0.884 | 0.037 | 0.750 |
| Fanout small [5, 5] | 0.500 | 0.881 | 0.039 | 0.759 |
| Fanout medium [15, 10] (default) | 0.525 | 0.888 | 0.035 | 0.744 |
| Fanout large [25, 15] | 0.517 | 0.892 | 0.038 | 0.756 |

*Network depth:* On Elliptic++ TX, 1-hop models perform substantially worse than 2–3 hop models in this sweep (AP 0.332 vs 0.516–0.534), consistent with the need for multi-hop neighborhood context. On DGraphFin, 2-hop is best in this sweep (AP 0.040), while 3-hop degrades to 0.037.

*Neighborhood sampling:* Fanout changes yield moderate variation on Elliptic++ TX in this sweep (AP 0.500–0.525 across fanout variants). On DGraphFin, the medium setting underperforms (AP 0.035), while small/large fanouts remain closer to the baseline range (~0.038–0.039).

### 5.4 Visualizations

**Elliptic++ TX - Training Curves and Model Comparison**

![Figure 5: Elliptic++ TX training curves (left: loss over epochs; right: validation AP over epochs) and model comparison bar chart for all models and ablation variants.](figures/elliptic_tx_training_curves.png)

![Figure 6: Elliptic++ TX model comparison across AUROC, AP, and F1 for all baselines and ablation variants.](figures/elliptic_tx_model_comparison.png)

**Elliptic++ Addr - Training Curves and Model Comparison**

![Figure 7: Elliptic++ Addr training curves and model comparison.](figures/elliptic_addr_training_curves.png)

![Figure 8: Elliptic++ Addr model comparison.](figures/elliptic_addr_model_comparison.png)

**DGraphFin Official - Training Curves and Model Comparison**

![Figure 9: DGraphFin (official split) training curves and model comparison.](figures/dgraphfin_training_curves.png)

![Figure 10: DGraphFin model comparison. Note the compressed y-axis for AP and F1 - all models achieve very low absolute scores due to extreme class imbalance.](figures/dgraphfin_model_comparison.png)

**DGraphFin Temporal - Training Curves and Model Comparison**

![Figure 11: DGraphFin (temporal split) training curves and model comparison.](figures/dgraphfin_temporal_training_curves.png)

![Figure 12: DGraphFin temporal split model comparison.](figures/dgraphfin_temporal_model_comparison.png)

**Additional Diagnostics - Elliptic++ TX**

![Figure 13: Elliptic++ TX ROC and PR curves for all models.](figures/elliptic_tx_roc_pr_curves.png)

![Figure 14: Elliptic++ TX confusion matrices at the tuned threshold.](figures/elliptic_tx_confusion_matrices.png)

![Figure 15: Elliptic++ TX t-SNE of test-node embeddings.](figures/elliptic_tx_tsne_embeddings.png)

![Figure 16: Elliptic++ TX ablation delta-AP relative to the aligned TR-GNN seed baseline.](figures/elliptic_tx_ablation_deltas.png)

**Additional Diagnostics - DGraphFin (Official)**

![Figure 17: DGraphFin ROC and PR curves.](figures/dgraphfin_roc_pr_curves.png)

![Figure 18: DGraphFin confusion matrices.](figures/dgraphfin_confusion_matrices.png)

![Figure 19: DGraphFin t-SNE of test-node embeddings.](figures/dgraphfin_tsne_embeddings.png)

![Figure 20: DGraphFin ablation delta-AP relative to the aligned TR-GNN seed baseline.](figures/dgraphfin_ablation_deltas.png)

**Additional Diagnostics - Elliptic++ Addr**

![Figure 21: Elliptic++ Addr ROC and PR curves.](figures/elliptic_addr_roc_pr_curves.png)

![Figure 22: Elliptic++ Addr confusion matrices.](figures/elliptic_addr_confusion_matrices.png)

![Figure 23: Elliptic++ Addr t-SNE of test-node embeddings.](figures/elliptic_addr_tsne_embeddings.png)

**Additional Diagnostics - DGraphFin (Temporal)**

![Figure 24: DGraphFin Temporal ROC and PR curves.](figures/dgraphfin_temporal_roc_pr_curves.png)

![Figure 25: DGraphFin Temporal confusion matrices.](figures/dgraphfin_temporal_confusion_matrices.png)

![Figure 26: DGraphFin Temporal t-SNE of test-node embeddings.](figures/dgraphfin_temporal_tsne_embeddings.png)

### 5.5 One-at-a-Time Intervention Study on DGraphFin

The initial multi-dataset benchmark showed that TR-GNN was competitive on Elliptic++ but not clearly better than R-GCN/GraphSAGE on DGraphFin. To operationally improve DGraphFin performance without overfitting to a single run, we executed a one-at-a-time (OAT) intervention study with a fixed decision policy and explicit promotion/keep rules.

Study setup (from `configs/studies/dgraphfin_oat.yaml`):
- screen stage: seed 42
- confirm stage: seeds 42, 123, 456
- primary metric: AP
- tie-break: Recall@100
- screen promotion rule: official split AP delta >= -0.0005
- confirm keep rules: official AP delta >= +0.001, official seed wins >= 2/3, temporal AP delta >= -0.0005

Baseline means used by the study:
- screen baseline AP: official 0.0402, temporal 0.0281
- confirm baseline AP: official 0.0388, temporal 0.0292

**Table 6: OAT intervention outcomes on DGraphFin (screen and confirm).**

| Intervention | Change | Screen dAP Official | Screen dAP Temporal | Promoted to confirm | Confirm dAP Official | Confirm dAP Temporal | Keep |
|---|---|---:|---:|:---:|---:|---:|:---:|
| I00_sum_aggr | mean -> sum aggregation | +0.0015 | +0.0024 | Yes | +0.0027 | +0.0012 | Yes |
| I01_focal_class_alpha | focal loss with class-conditional alpha | -0.0134 | -0.0067 | No | - | - | No |
| I02_class_balanced_ce | class-balanced CE | -0.0025 | +0.0014 | No | - | - | No |
| I03_balanced_pos_sampler | positive-aware sampler | -0.0127 | -0.0088 | No | - | - | No |
| I04_feature_scale_missing | z-score + missing indicators | -0.0002 | +0.0017 | Yes | +0.0006 | +0.0004 | No |
| I05_relative_time_encoding | relative/delta time encoding | +0.0039 | +0.0064 | Yes | +0.0060 | +0.0039 | Yes |
| I06_quantile_time_bins | quantile time binning | -0.0018 | +0.0013 | No | - | - | No |
| I07_causal_eval_mode | causal masking at eval | -0.0011 | +0.0012 | No | - | - | No |
| I08_attn_trgnn_layer | attention aggregation in TRGNNConv | +0.0000 | +0.0018 | Yes | +0.0014 | +0.0000 | Yes |
| I09_reverse_edges_relid | reverse edges with distinct relation IDs | +0.0132 | +0.0148 | Yes | +0.0144 | +0.0143 | Yes |

The strongest single intervention was `I09_reverse_edges_relid` by a wide margin. Four interventions passed confirm keep (`I00`, `I05`, `I08`, `I09`), then a cumulative greedy pass selected the final deployable set.

**Table 7: Cumulative greedy acceptance path.**

| Step | Candidate | Incremental dAP Official | Incremental dAP Temporal | Accepted | Current cumulative label |
|---:|---|---:|---:|:---:|---|
| 1 | I09_reverse_edges_relid | +0.0153 | +0.0142 | Yes | I09_reverse_edges_relid |
| 2 | I05_relative_time_encoding | -0.0001 | -0.0004 | No | I09_reverse_edges_relid |
| 3 | I00_sum_aggr | +0.0016 | +0.0008 | Yes | I09_reverse_edges_relid+I00_sum_aggr |
| 4 | I08_attn_trgnn_layer | -0.0016 | -0.0006 | No | I09_reverse_edges_relid+I00_sum_aggr |

Final study-selected configuration:
- `I09_reverse_edges_relid + I00_sum_aggr`

This was serialized into:
- `configs/dgraphfin_promoted.yaml`
- `configs/dgraphfin_temporal_promoted.yaml`

### 5.6 External Validation of Promoted Presets in the Standard Pipeline

After selecting the cumulative winner from the study runner, we validated it using the normal pipeline entrypoint:

`uv run python scripts/run_all.py --configs configs/dgraphfin_promoted.yaml configs/dgraphfin_temporal_promoted.yaml --seeds 42 123 456 --skip-download`

This step is important because it checks that gains are reproducible outside the study orchestration code path.

**Table 8: AP before vs after promoted presets (mean over seeds 42, 123, 456).**

| Model | Official AP (initial) | Official AP (promoted) | Official dAP | Temporal AP (initial) | Temporal AP (promoted) | Temporal dAP |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0268 | 0.0268 | +0.0000 | 0.0173 | 0.0173 | +0.0000 |
| Deep MLP | 0.0271 | 0.0271 | +0.0000 | 0.0172 | 0.0172 | +0.0000 |
| GraphSAGE | 0.0379 | 0.0427 | +0.0048 | 0.0312 | 0.0345 | +0.0033 |
| R-GCN | 0.0401 | 0.0529 | +0.0128 | 0.0308 | 0.0436 | +0.0128 |
| TR-GNN | 0.0390 | 0.0561 | +0.0171 | 0.0293 | 0.0440 | +0.0147 |

The promoted settings improve every graph model (GraphSAGE, R-GCN, TR-GNN), while feature-only baselines (MLP, Deep MLP) remain unchanged as expected. This indicates that the winning changes primarily improve graph construction and message aggregation quality rather than simply overfitting TR-GNN internals.

**Table 9: TR-GNN detailed before/after metrics under promoted presets.**

| Metric | Official initial | Official promoted | Official delta | Temporal initial | Temporal promoted | Temporal delta |
|---|---:|---:|---:|---:|---:|---:|
| AUROC | 0.7597 | 0.8276 | +0.0679 | 0.7963 | 0.8542 | +0.0579 |
| AP | 0.0390 | 0.0561 | +0.0171 | 0.0293 | 0.0440 | +0.0147 |
| F1 | 0.0848 | 0.1061 | +0.0212 | 0.0705 | 0.0928 | +0.0223 |
| Recall@100 | 0.0039 | 0.0066 | +0.0027 | 0.0047 | 0.0057 | +0.0011 |
| Recall@1000 | 0.0343 | 0.0437 | +0.0095 | 0.0306 | 0.0444 | +0.0138 |

Consistency check between study runner and standard pipeline:
- study cumulative TR-GNN AP: official 0.0556, temporal 0.0442
- external promoted run TR-GNN AP: official 0.0561, temporal 0.0440

The differences are very small (< 0.0005 AP), confirming that the promoted gains are reproducible under the normal experiment flow.

**Promoted Run Visualizations**

![Figure 27: DGraphFin promoted (official split) model comparison after applying the selected intervention set.](figures/dgraphfin_promoted_model_comparison.png)

![Figure 28: DGraphFin promoted (temporal split) model comparison after applying the selected intervention set.](figures/dgraphfin_temporal_promoted_model_comparison.png)

![Figure 29: DGraphFin promoted (official split) training curves.](figures/dgraphfin_promoted_training_curves.png)

![Figure 30: DGraphFin promoted (temporal split) training curves.](figures/dgraphfin_temporal_promoted_training_curves.png)

### 5.7 Hypotheses for Why Some Changes Worked and Others Did Not

The study results support several concrete hypotheses.

Why promoted changes likely worked:

1. `I09_reverse_edges_relid` (strongest gain):
adding reverse edges increases reachable context for directed transactions without discarding directionality (because reverse edges get distinct relation IDs). Fraud patterns often depend on reciprocal or return-flow structure that is under-observed in strictly one-direction message passing.

2. `I00_sum_aggr` (useful incremental gain after `I09`):
sum aggregation preserves neighborhood mass/volume signals that mean aggregation normalizes away. Once reverse edges expand neighborhoods, preserving total message magnitude appears beneficial for ranking suspicious high-activity subgraphs.

Why individually useful changes were not kept in the final cumulative set:

1. `I05_relative_time_encoding`:
helpful alone, but after `I09` it produced slightly negative incremental AP in the cumulative step. A plausible explanation is redundancy: reverse-edge expansion may already expose enough temporal-path context that extra relative-time parametrization adds variance without net signal gain.

2. `I08_attn_trgnn_layer`:
small positive standalone confirm delta, but negative incremental effect once `I09+I00` is active. Attention can over-focus on noisy high-degree neighborhoods in heavily imbalanced data, hurting calibrated ranking when simpler aggregation already captures dominant structure.

Why non-promoted or dropped changes likely underperformed:

1. `I01_focal_class_alpha` and `I03_balanced_pos_sampler`:
both sharply hurt screen AP on official split. Under this label ratio, stronger reweighting/oversampling can distort probability calibration and increase false positives in top-ranked predictions.

2. `I02_class_balanced_ce`, `I06_quantile_time_bins`, `I07_causal_eval_mode`:
none met screen promotion criteria. These were either mildly negative on official AP or too small to justify confirmation budget, suggesting limited marginal value under current architecture/training dynamics.

3. `I04_feature_scale_missing`:
promoted and stable, but confirm official dAP (+0.0006) did not clear the +0.001 keep threshold. This looks like a low-variance but low-effect improvement; potentially useful in larger sweeps, but not strong enough for the current promoted preset.

---

## 6. Discussion

### 6.1 Deep Learning Understanding

**Learned vs. non-learned parameters.** All models consist entirely of learned parameters (weights, biases, embedding tables) and non-parametric operations. The table below summarizes:

| Component | Learned? | Examples |
|-----------|:---:|---------|
| Linear layers (weights, biases) | Yes | All MLP, SAGEConv, RGCNConv, TRGNNConv layers |
| Embedding tables | Yes | TR-GNN relation embedding (R × 32), time embedding (T × 32) |
| LayerNorm (scale, shift) | Yes | γ, β parameters in all graph models |
| ReLU activation | No | Fixed nonlinearity, no parameters |
| Mean aggregation | No | Fixed operation: sum / count |
| Dropout mask | No | Stochastic binary mask, no learned parameters |

Approximate total parameter counts (for Elliptic++ TX with 182 input features):
- **MLP**: ~23,700 parameters (2 linear layers)
- **Deep MLP** (2×256 + LayerNorm): ~114,200 parameters
- **GraphSAGE**: ~80,400 parameters (2 SAGEConv + LayerNorm + classifier)
- **R-GCN** (1 relation): ~80,400 parameters (2 RGCNConv with basis decomposition + LayerNorm + classifier). Note: with a single relation type, R-GCN and GraphSAGE have nearly identical parameter counts.
- **TR-GNN** (1 relation, 49 time steps): ~181,200 parameters (embeddings + 2 TRGNNConv with message/update MLPs + residual projections + LayerNorm + classifier)

On DGraphFin (11 relations, 100 time steps, 17 input features), Deep MLP has ~72,000 parameters and TR-GNN has approximately 140,900 parameters. The parameter increase from GraphSAGE/R-GCN to TR-GNN stems from the embedding tables and the explicit message and update MLPs that replace the simpler convolutional update rules.

**Loss function.** Weighted cross-entropy is our default loss, with class weights computed as inverse frequency (w_c = N_labeled / (C · n_c)). This directly addresses the ~10:1 class imbalance in Elliptic++ and ~78:1 in DGraphFin by increasing the gradient contribution of minority-class (illicit) samples. Focal loss (α = 0.25, γ = 2.0) [9] provides an alternative that down-weights well-classified examples regardless of class, focusing optimization on hard cases near the decision boundary. Both losses mask unlabeled nodes (y = −1) to prevent the model from receiving signal from unverified labels.

**Overfitting analysis.** We employ three complementary regularization strategies: (1) dropout (p = 0.3) after each hidden layer introduces noise during training, preventing co-adaptation of features; (2) early stopping with patience 20 on validation AP halts training before the model memorizes training patterns; (3) weight decay (λ = 10⁻⁴) in Adam applies L2 regularization to all parameters. In most GNN runs, early stopping triggers well before 200 epochs (often in the 20–90 epoch range), but some DGraphFin MLP/Deep MLP runs continue near the epoch limit. This pattern is consistent with weaker validation-signal changes in the feature-only models under extreme class imbalance. The MLP shows the most pronounced train–validation gap on Elliptic++ TX (validation AP stabilizes early while training loss continues decreasing), while graph-based models exhibit tighter generalization gaps, suggesting that graph structure acts as an implicit regularizer by encouraging locally consistent predictions.

**Hyperparameter choices.** Hidden dimension 128 provides sufficient capacity for binary classification while keeping models tractable on the 3.7M-node DGraphFin graph. Two message-passing layers give a 2-hop receptive field, which is standard for GNNs and avoids oversmoothing that can occur with deeper networks. In our seed-42 depth sweep (Table 5), 1-hop models perform substantially worse than 2–3 hop models on Elliptic++ TX. Relation and time embedding dimensions of 32 are small relative to the hidden dimension (128) to prevent edge metadata from overwhelming node features in the concatenated message. Neighbor sampling fanout provides a compute/quality trade-off: in our seed-42 sweep, Elliptic++ TX is moderately sensitive to fanout, while DGraphFin shows unstable but small-absolute differences. Batch size 1024 was chosen for memory efficiency on GPU.

**Optimizer.** Adam [12] is used for all models because its adaptive per-parameter learning rates handle the heterogeneous gradient magnitudes across embedding tables, convolution weights, and normalization parameters. Adam is the standard optimizer for GNN training in PyTorch Geometric and requires minimal learning rate tuning compared to SGD with momentum.

**Framework and existing code.** All models are implemented in PyTorch (v2.8) with PyTorch Geometric (PyG) [11]. We use PyG's built-in `SAGEConv`, `RGCNConv`, and `NeighborLoader` implementations. The MLP/Deep MLP baselines, TR-GNN model, TRGNNConv layer, training loop, metric computation, dataset loading with preprocessing, temporal/random split logic, and experiment orchestration are custom implementations. TensorBoard is used for experiment tracking and visualization.

### 6.2 Results Analysis

The experimental results paint a nuanced picture of when temporal and relational encodings help fraud detection. The clearest finding is that **graph structure is the dominant factor**: moving from feature-only MLPs to message passing yields the largest performance gains. On Elliptic++ TX, GraphSAGE improves AP by +28.8 points over the MLP baseline (0.2140->0.5017, Table 2), and Recall@100 improves by +0.166 (0.0596->0.2255, Table 3). TR-GNN provides an additional AP improvement on Elliptic++ TX, improving over the strongest AP baseline (R-GCN) by +1.4 points on average (0.5119->0.5255). The deep MLP narrows the gap relative to the shallow MLP but still underperforms graph models, reinforcing that structure, not just parameter count, drives performance.

**TR-GNN's benefit is initially dataset-dependent, but can be recovered on DGraphFin with targeted interventions.** In the base matrix (Tables 2-3), TR-GNN is strongest on Elliptic++ TX and competitive on Elliptic++ Addr, but does not lead DGraphFin AP. The OAT study then identified a reproducible intervention pair (`reverse_edges_relid + sum_aggr`) that changes this conclusion in external validation. With promoted presets, TR-GNN becomes the best AP model on both DGraphFin splits: official AP rises from 0.0390 to 0.0561 (+0.0171), and temporal AP rises from 0.0293 to 0.0440 (+0.0147).

**The promoted gains are not TR-GNN-only; they improve graph representations broadly.** GraphSAGE and R-GCN also gain AP under the promoted presets (official: +0.0048 and +0.0128; temporal: +0.0033 and +0.0128). Feature-only models are unchanged. This pattern supports the hypothesis that the largest DGraphFin bottleneck was graph construction and aggregation semantics (directed reachability + neighborhood mass signal), not only TR-GNN-specific parameterization.

**Comparing split strategies on DGraphFin** still shows temporal generalization is harder than official evaluation, but the gap shrinks materially after promotion. Before promotion, TR-GNN AP was 0.0390 (official) vs 0.0293 (temporal). After promotion, it is 0.0561 vs 0.0440. The temporal split remains harder, yet no longer collapses to the earlier low-AP regime.

### 6.3 Limitations

Several limitations constrain the scope of our findings. First, we evaluate only two datasets; generalization to other financial domains (e.g., insurance, healthcare) remains unverified. Second, the temporal encoding uses discrete bucketing rather than continuous-time representations, which may lose fine-grained temporal information. Third, our neighbor sampling strategy introduces variance across mini-batches, and full-batch inference for evaluation is memory-intensive on DGraphFin. Fourth, the Elliptic++ address view lacks temporal information entirely, meaning TR-GNN's time embeddings cannot contribute on that configuration. Fifth, while main and promoted comparisons use 3 seeds (42, 123, 456), we do not report formal significance tests or confidence intervals for intervention deltas. Sixth, the OAT process is decision-focused (promote/keep) and therefore does not exhaustively evaluate higher-order interactions among all intervention combinations. Finally, we do not test whether the promoted DGraphFin interventions transfer to other directed fraud graphs.

### 6.4 Future Work

Promising directions include: (1) heterogeneous graph modeling for the Elliptic++ hetero view, which connects both transactions and addresses in a bipartite structure; (2) interaction-aware intervention search (e.g., pairwise and Bayesian optimization) to go beyond one-at-a-time screening; (3) continuous-time encodings (e.g., sinusoidal or learnable basis functions) for datasets with fine-grained timestamps; (4) self-supervised pre-training on unlabeled nodes to leverage the large fraction of unknown labels for representation learning; and (5) calibration-aware imbalance handling that jointly optimizes AP and alert precision at operational review budgets.
---

## 7. Conclusion

We presented TR-GNN, a temporal-relational graph neural network for fraud detection that jointly encodes edge relation types and temporal information through learned embeddings in message passing. Across the baseline benchmark matrix, the main result remains that graph structure is the largest performance driver: message-passing models substantially outperform feature-only MLP baselines, and TR-GNN is strongest on Elliptic++ TX.

The additional contribution of this work is the end-to-end operationalization loop on DGraphFin: hypothesis generation, one-at-a-time intervention testing, confirm-stage gating, cumulative selection, and external validation in the standard pipeline. The study selected a compact promoted set (`I09_reverse_edges_relid + I00_sum_aggr`) rather than adopting every individually positive intervention.

After operationalization, TR-GNN becomes the top AP model on both DGraphFin splits in 3-seed runs:
- official AP: 0.0390 -> 0.0561 (+0.0171)
- temporal AP: 0.0293 -> 0.0440 (+0.0147)

The same promoted settings also improve GraphSAGE and R-GCN, while MLP and Deep MLP remain unchanged, supporting a model-agnostic interpretation: the highest-leverage gains came from graph construction and aggregation semantics.

The practical recommendation is therefore two-stage: first, establish graph message passing as the baseline capability; second, use a decision-driven intervention framework (screen -> confirm -> cumulative) to operationalize only those changes that survive multi-seed and cross-split guardrails.

### 7.1 Adopted Changes and Reproducibility

Adopted promoted presets:
- `configs/dgraphfin_promoted.yaml`
- `configs/dgraphfin_temporal_promoted.yaml`

Adopted settings:
- `dataset.add_reverse_edges = true`
- `model.aggr = sum`

Study-to-pipeline consistency:
- study cumulative TR-GNN AP: official 0.0556, temporal 0.0442
- external pipeline TR-GNN AP: official 0.0561, temporal 0.0440

The close agreement confirms that the selected interventions transfer from study runner outputs to the regular training/evaluation workflow.

---
## References

[1] Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD Workshop on Anomaly Detection in Finance*.

[2] Bellei, C., et al. (2024). Elliptic2: A Dataset for Financial Network Analysis. *NeurIPS Datasets and Benchmarks Track*.

[3] Huang, Y., et al. (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection. *NeurIPS Datasets and Benchmarks Track*.

[4] Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). Modeling Relational Data with Graph Convolutional Networks. *European Semantic Web Conference (ESWC)*.

[5] Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *Advances in Neural Information Processing Systems (NeurIPS)*.

[6] Kipf, T. N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *International Conference on Learning Representations (ICLR)*.

[7] Rossi, E., Chamberlain, B., Frasca, F., Eynard, D., Monti, F., & Bronstein, M. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. *ICML Workshop on Graph Representation Learning*.

[8] Xu, D., Ruan, C., Korpeoglu, E., Kumar, S., & Achan, K. (2020). Inductive Representation Learning on Temporal Graphs. *International Conference on Learning Representations (ICLR)*.

[9] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *IEEE International Conference on Computer Vision (ICCV)*.

[10] Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for Datasets. *Communications of the ACM*.

[11] Fey, M. & Lenssen, J. E. (2019). Fast Graph Representation Learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds*.

[12] Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *International Conference on Learning Representations (ICLR)*.

---

## Appendix A: Sample Dataset Records

The tables below show transposed sample records from each dataset view (field names as rows, sample records as columns). These are representative examples drawn from the actual data to illustrate the structure and content of each dataset. To regenerate these tables from your local data, run: `uv run python scripts/generate_sample_tables.py`

### A.1 Elliptic++ Transaction View

Each node represents a Bitcoin transaction. Features include a time step, 93 local features (derived from transaction metadata), and 72 aggregate features (derived from 1-hop neighborhood statistics). Labels: illicit (fraudulent), licit (legitimate), or unknown.

| Field | Sample 1 (Illicit) | Sample 2 (Licit) | Sample 3 (Unknown) |
|---|---|---|---|
| txId | 3205536 | 68869 | 3321 |
| Time step | 1 | 1 | 1 |
| Local\_feature\_1 | −0.1512 | −0.1143 | −0.1696 |
| Local\_feature\_2 | −0.1550 | −0.1847 | −0.1847 |
| Local\_feature\_3 | 0.4636 | −1.2014 | −1.2014 |
| Local\_feature\_4 | 0.4033 | 0.0281 | −0.1220 |
| Local\_feature\_5 | −0.0439 | −0.0439 | −0.0439 |
| Aggregate\_feature\_2 | −0.1887 | −0.1737 | −0.2009 |
| Aggregate\_feature\_3 | −0.0991 | −0.0568 | −0.1168 |
| Aggregate\_feature\_4 | −0.1888 | −0.1792 | −0.1906 |
| Aggregate\_feature\_5 | 0.2182 | 2.1053 | −0.0147 |
| Aggregate\_feature\_6 | −1.0515 | 1.2567 | −0.0188 |
| class | illicit | licit | unknown |

*Note: Feature names are anonymized in the original dataset. Values are sampled from the actual data.*

### A.2 Elliptic++ Address (Wallet) View

Each node represents a Bitcoin wallet address. Named features describe wallet-level transaction summaries (55 features total; a representative subset is shown). Labels follow the same scheme as the TX view.

| Field | Sample 1 (Illicit) | Sample 2 (Licit) | Sample 3 (Unknown) |
|---|---|---|---|
| address | 111iu559diy1cBDTP... | 111112TykSw72ztDN... | 1111DAYXhoxZx2tsR... |
| Time step | 32 | 25 | 25 |
| num\_txs\_as\_sender | 1 | 0 | 0 |
| num\_txs\_as\_receiver | 1 | 1 | 8 |
| lifetime\_in\_blocks | 1 | 0 | 46,370 |
| total\_txs | 2 | 1 | 8 |
| btc\_transacted\_total | 0.0563 | 0.0106 | 0.2730 |
| btc\_transacted\_mean | 0.0282 | 0.0106 | 0.0341 |
| btc\_sent\_total | 0.0282 | 0.0000 | 0.0000 |
| btc\_received\_total | 0.0282 | 0.0106 | 0.2730 |
| fees\_total | 0.0007 | 0.0070 | 0.0024 |
| fees\_mean | 0.0004 | 0.0070 | 0.0003 |
| transacted\_w\_address\_total | 3 | 24 | 8 |
| class | illicit | licit | unknown |

*Note: Addresses are truncated for display. Full table (55 features) can be generated with `uv run python scripts/generate_sample_tables.py`. Values are sampled from the actual data.*

### A.3 DGraphFin

Each node represents a user in a large-scale financial network. All 17 features are anonymized. Edge types (11 total) encode different relationship categories. Labels: normal (0), fraud (1), or background (2/3, treated as unlabeled).

| Field | Sample 1 (Normal) | Sample 2 (Fraud) | Sample 3 (Background) |
|---|---|---|---|
| node\_id | 7 | 1343 | 0 |
| Feature\_0 | 1.0000 | 1.0000 | 0.0000 |
| Feature\_1 | 7.0000 | 4.0000 | 5.0000 |
| Feature\_2 | 2.9700 | −1.0000 | −1.0000 |
| Feature\_3 | 2.6850 | −1.0000 | −1.0000 |
| Feature\_4 | 0.9040 | −1.0000 | −1.0000 |
| Feature\_5 | 0.9000 | −1.0000 | −1.0000 |
| Feature\_6 | 1.1250 | −1.0000 | −1.0000 |
| Feature\_7 | 0.0120 | −1.0000 | −1.0000 |
| Feature\_8 | 0.9950 | −1.0000 | −1.0000 |
| Feature\_9 | 0.8844 | −1.0000 | −1.0000 |
| Feature\_10 | 1.0000 | 0.0000 | 0.0000 |
| Feature\_11 | 0.0960 | −1.0000 | −1.0000 |
| Feature\_12 | 0.1156 | −1.0000 | −1.0000 |
| Feature\_13 | 0.0168 | −1.0000 | −1.0000 |
| Feature\_14 | 0.7778 | −1.0000 | −1.0000 |
| Feature\_15 | 0.0017 | −1.0000 | −1.0000 |
| Feature\_16 | 0.1111 | −1.0000 | −1.0000 |
| label | normal (0) | fraud (1) | background (2) |

*Note: All feature values are anonymized in the original dataset. The −1.0000 values in the fraud and background samples indicate missing or masked features. Values are sampled from the actual data.*

---

## Team Contributions

| Member | Contribution |
|--------|-------------|

