# Temporal-Relational Graph Neural Networks for Financial Fraud Detection

**Gustavo Rubim**
**Michael Keading**

Georgia Institute of Technology CS 7643 Deep Learning, Spring 2026

---

## Abstract

This report presents a model-evolution study for fraud detection on two financial graph datasets (Elliptic++ and DGraphFin) using five model families: MLP, Deep MLP, GraphSAGE, R-GCN, and TR-GNN. Baseline results show that graph message passing is the dominant performance driver, with TR-GNN achieving the strongest AP on Elliptic++ TX (0.5255 ± 0.0042). DGraphFin remains difficult for all models, with best baseline AP of 0.0400 ± 0.0009 (R-GCN, official split). We then run a one-at-a-time (OAT) optimization study on DGraphFin: the winning cumulative preset (reverse edges + sum aggregation) raises TR-GNN AP from 0.0390 to 0.0561 ± 0.0004 on the official split and from 0.0293 to 0.0440 ± 0.0003 on the temporal split, with gains reproduced in the standard pipeline. Beyond the specific model improvements, the gated screen-confirm-cumulative intervention flow is a reusable methodology for systematic GNN optimization under real-world constraints.

---

## 1. Problem and Objectives

Financial fraud detection on transaction graphs is constrained by class imbalance, partial labels, and temporal drift. The objective of this work is not only to propose TR-GNN, but to identify which changes materially improve deployable performance under controlled multi-seed validation.

Primary objectives:
- Establish a baseline capability matrix across model families and dataset configurations.
- Isolate component effects through targeted ablations.
- Run an operational optimization loop (screen → confirm → cumulative) on DGraphFin.
- Freeze a final architecture/configuration backed by reproducible gains in the standard pipeline.

Success criteria:
- AP is the primary metric.
- Decisions are made with explicit gates, not single-run intuition.
- Final promoted gains transfer from study runner to normal training pipeline.

This work proceeded in three phases. First, a baseline infrastructure and five-model comparison were established across four dataset/split configurations. Second, a systematic hypothesis analysis identified seven bottleneck categories and ten concrete interventions (documented in `docs/hypotesis.md`). Third, the OAT study operationalized these interventions through gated promotion. This phased approach is reflected in the evidence flow of Section 4.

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

### 2.2 Network Shape and Topology Diagnostics

Beyond metadata counts, we computed graph-structure diagnostics to characterize connectivity, degree concentration, and potential message-passing bottlenecks before model comparison. Metrics were generated with `scripts/network_analyses.py` and saved under `network_analyises/`.

Methodological notes:
- Graphs are treated as directed for density (`m / (n(n-1))`), but connectivity components are measured on the undirected projection when exact computation is feasible.
- Degree statistics use total degree (`in-degree + out-degree`).
- Degree inequality is measured with the Gini coefficient.
- Heavy-tail behavior is summarized by a log-log CCDF tail fit (slope and `R^2`).
- Exact connected-component computation was run for Elliptic++ TX; for larger graphs, component metrics were skipped for tractability.
- For Elliptic++ Address, repeated wallet identifiers in `wallets_features.csv` were deduplicated to unique wallet IDs for topology-only analysis; this changes node count versus Table 1.

**Table 1A. Structural topology diagnostics (from `network_analyises/*/metrics.json`).**

| Metric | Elliptic++ TX | Elliptic++ Addr* | DGraphFin |
|---|---:|---:|---:|
| Nodes used in topology analysis | 203,769 | 822,942 | 3,700,550 |
| Edges | 234,355 | 2,868,964 | 4,300,999 |
| Edge/node ratio | 1.15 | 3.49 | 1.16 |
| Directed density | 5.64e-06 | 4.24e-06 | 3.14e-07 |
| Average degree | 2.30 | 6.97 | 2.32 |
| Median degree | 2 | 2 | 2 |
| P99 degree | 13 | 74 | 8 |
| Max degree | 473 | 37,841 | 882 |
| Degree Gini | 0.355 | 0.719 | 0.339 |
| Tail slope (CCDF fit) | -2.16 | -1.03 | -3.22 |
| Tail-fit `R^2` | 0.874 | 0.974 | 0.925 |
| # connected components (exact) | 49 | — | — |
| Giant component fraction (exact) | 0.0387 | — | — |
| Fraud rate on known labels (analysis set) | 9.76% | 5.38% | 1.27% |

\*Elliptic++ Address topology diagnostics use deduplicated unique wallet IDs.

To make the structural differences easier to inspect quickly, we include report-ready visual diagnostics generated from the same analysis run.

| Elliptic++ TX | Elliptic++ Addr | DGraphFin |
|---|---|---|
| ![Elliptic++ TX topology overview.](figures/network_elliptic_tx_overview_card.png) | ![Elliptic++ Addr topology overview.](figures/network_elliptic_addr_overview_card.png) | ![DGraphFin topology overview.](figures/network_dgraphfin_overview_card.png) |

**Figure NS1.** Topology overview cards across datasets. These summarize node/edge scale, density, degree inequality, tail behavior, and fraud prevalence in one compact visual per dataset.

| Elliptic++ TX | Elliptic++ Addr | DGraphFin |
|---|---|---|
| ![Elliptic++ TX degree profile.](figures/network_elliptic_tx_degree_profile.png) | ![Elliptic++ Addr degree profile.](figures/network_elliptic_addr_degree_profile.png) | ![DGraphFin degree profile.](figures/network_dgraphfin_degree_profile.png) |

**Figure NS2.** Degree-profile comparisons (histograms and CCDFs). The Address view exhibits the heaviest tail and strongest hub concentration, while DGraphFin is large but mostly low-degree with a steeper tail decay.

| Elliptic++ TX | Elliptic++ Addr | DGraphFin |
|---|---|---|
| ![Elliptic++ TX sampled network snapshot.](figures/network_elliptic_tx_network_snapshot.png) | ![Elliptic++ Addr sampled network snapshot.](figures/network_elliptic_addr_network_snapshot.png) | ![DGraphFin sampled network snapshot.](figures/network_dgraphfin_network_snapshot.png) |

**Figure NS3.** Sampled network snapshots. TX appears fragmented into small islands, Address shows dense hub-centered neighborhoods, and DGraphFin shows broad sparse connectivity with weaker local branching.

![Elliptic++ TX connected-component profile.](figures/network_elliptic_tx_component_sizes.png)

**Figure NS4.** Elliptic++ TX component-size distribution. This visual supports the measured low giant-component fraction (`3.87%`) and explains why long-range propagation across the full graph is limited.

Interpretation by dataset:

**Elliptic++ TX.**  
The transaction graph is sparse (density `5.64e-06`) with low median degree (2) and modest inequality (Gini `0.355`), but it is also fragmented into 49 connected components with a very small giant component fraction (`3.87%`). This fragmentation is consistent with the temporal-batch nature of the dataset and implies that global diffusion across the full graph is limited. In practical terms, models gain from local structure and temporal ordering, but cannot rely on a single giant connected substrate.

**Elliptic++ Address.**  
The address graph is structurally different: much higher connectivity pressure (edge/node `3.49`, avg degree `6.97`) and extremely high concentration (Gini `0.719`, max degree `37,841`, heavy tail slope `-1.03`). This is a hub-dominated regime where a small subset of wallets acts as structural attractors. That profile helps explain why graph models still outperform feature-only baselines, but also why training can be sensitive to sampling/aggregation choices: neighborhoods are highly imbalanced and can be dominated by super-hubs.

**DGraphFin.**  
DGraphFin is the sparsest in density (`3.14e-07`) despite being the largest by far, with low local branching (median degree `2`, P99 degree `8`) and a steeper tail (`-3.22`) than Elliptic++ Address. This indicates weaker hub dominance and more uniformly low-degree neighborhoods. Combined with extreme class imbalance (~`1.27%` fraud among known labels), this creates a regime where weak local fraud signal propagation is a central challenge. This is consistent with the low AP baseline floor and with the observed gains from topology-level interventions (for example reverse edges + sum aggregation in the OAT phase).

Cross-dataset implications for model design:
- Graph message passing is essential, but the *reason* differs by dataset: temporal-fragmented local structure in TX, hub-mediated structure in Address, and sparse weak-signal structure in DGraphFin.
- A single sampler/fanout strategy is unlikely to be optimal across all datasets because degree distributions differ materially (especially Address vs DGraphFin).
- For DGraphFin, improvements are more likely from connectivity engineering and signal routing than from loss-only adjustments, matching the intervention outcomes in Section 4.
- For Elliptic++ TX, temporal-aware modeling remains justified because structural fragmentation limits purely static neighborhood context.

This topology section is intended to ground the model-evolution narrative: the architecture and intervention choices in Sections 3-4 are motivated not only by benchmark performance but also by measurable graph-shape constraints.

### 2.3 Shared Training Protocol

- Seeds: 42, 123, 456 (except screen-stage studies where noted).
- Primary metric: AP.
- Supporting metrics: AUROC, F1, Recall@100, Recall@1000.
- Reported standard deviations use population std across the three seeds (ddof = 0).
- Unknown labels are excluded from loss/metrics and retained for message passing.
- Early stopping monitors validation AP.

Approximate training times per model per seed: MLP and Deep MLP complete in under 5 minutes; GNN models (GraphSAGE, R-GCN, TR-GNN) require 15–40 minutes on DGraphFin depending on configuration, with Elliptic++ runs faster due to smaller graph size. The full OAT study comprised 10 screen runs, 5 confirm runs (3 seeds each), and 4 cumulative runs (3 seeds each), totaling approximately 100 individual training runs. Exact per-run wall-clock times were not logged.

This setup ensures metric comparability across Sections 4.1 to 4.4.

### 2.4 Related Work

**Graph anomaly detection on financial data.** Weber et al. [1] introduced Elliptic for Bitcoin AML; Bellei et al. [2] extended it to Elliptic++ with address-level views. Huang et al. [3] proposed DGraphFin with 3.7M nodes across 11 edge types, establishing benchmarks where TGAT achieved the best AP of 0.044 and AUC of 0.792 on a random 70/15/15 split with undirected edges. Our work uses the official split with directed edges, making direct AP comparison approximate but directionally informative.

**GNN architectures for node classification.** GCN [6] introduced spectral-inspired convolutional aggregation. GraphSAGE [5] scaled to large graphs via neighborhood sampling and mean pooling. R-GCN [4] added relation-specific weight matrices through basis decomposition for heterogeneous graphs. Our capability ladder (Section 3.1) builds on this progression to attribute gains to structure, relations, and time.

**Temporal graph learning.** TGN [7] and TGAT [8] inject temporal information via memory modules and temporal attention, respectively. TR-GNN uses a simpler approach: learned time embeddings concatenated into messages, trading architectural complexity for training stability under extreme class imbalance (1.3% fraud rate on DGraphFin).

**Loss functions for imbalanced detection.** Focal loss [9] down-weights easy examples to concentrate learning on hard cases. We test class-conditional focal, class-balanced CE, and positive sampling as interventions, finding that loss-side changes underperform graph-construction changes on DGraphFin — the bottleneck is signal propagation, not loss calibration.

---

## 3. Method

### 3.1 Capability Ladder

The capability ladder isolates what each model family contributes, from raw node features to full temporal-relational message passing.

```mermaid
flowchart LR
    A["MLP<br/>Node features only"] --> B["Deep MLP<br/>More capacity, no graph"];
    B --> C["GraphSAGE<br/>+ Neighborhood aggregation"];
    C --> D["R-GCN<br/>+ Relation-specific transforms"];
    D --> E["TR-GNN<br/>+ Temporal and relation embeddings in messages"];
```

**Figure 1.** Model capability ladder used in the baseline matrix.

This ladder is used to attribute gains to structure, relations, and time in the baseline matrix (Section 4.1).

### 3.2 Model Family Descriptions

**MLP.** Two-layer feedforward network operating on node features only. Establishes the feature-only performance ceiling and confirms whether graph structure adds value.

**Deep MLP.** Wider and deeper MLP with the same input features but additional capacity (more hidden units and layers). Tests whether non-graph capacity alone can close the gap with GNN models.

**GraphSAGE** [5]. Samples and aggregates neighbor features via mean pooling. Adds graph structural information without relation or time awareness, isolating the contribution of message passing.

**R-GCN** [4]. Uses relation-specific weight matrices with basis decomposition to differentiate edge types during message passing. Adds relation awareness on top of GraphSAGE's neighborhood aggregation.

**TR-GNN** (ours). Concatenates learned relation and time embeddings into messages before aggregation, then applies a message MLP followed by aggregation and an update MLP with residual connections. Adds temporal awareness on top of R-GCN's relational capability. The time and relation embedding toggles are independently ablatable (Section 4.2).

### 3.3 TR-GNN Message-Passing Mechanics

TR-GNN injects relation and time information directly into message computation before aggregation.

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

**Figure 2.** TR-GNN message → aggregate → update block with residual path.

The relation and time toggles are independently ablatable, enabling causal contribution testing in Section 4.2.

### 3.4 Training and Evaluation Pipeline

The training-to-decision pipeline is shared across all model families and dataset configurations.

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

### 3.5 Ablation Taxonomy and Intent

Before running the optimization study, we define what each ablation family is designed to test.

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

Each ablation family tests a falsifiable null hypothesis about TR-GNN's design. Rejection of a null hypothesis implies the corresponding component is causally necessary for performance.

**Table 6B. Ablation falsification hypotheses.**

| Family | Null hypothesis | If rejected, implies |
|---|---|---|
| Component (`use_rel`, `use_time`) | Relation/time embeddings add noise, not signal | These embeddings are causally necessary for ranking quality |
| Loss (focal, focal+component) | Cross-entropy is already optimal under class imbalance | Loss calibration is a performance bottleneck |
| Aggregation (`sum_aggr`) | Mean and sum produce equivalent ranking quality | Neighborhood cardinality carries discriminative signal |
| Depth (1/2/3 layers) | 2-hop receptive field is optimal | The model needs more or fewer hops for the given topology |
| Sampling (fanout small/medium/large) | Default fanout [15,10] is robust across datasets | Sampling budget materially affects downstream metrics |

These hypotheses map to the H1–H7 bottleneck framework in `docs/hypotesis.md`: component ablations target H2 (message-passing power), loss ablations target H3 (class imbalance), and sampling/depth ablations target H6 (hyperparameter rigidity). The OAT study (Section 4.3) later tests H1, H4, H5, and H7 through dedicated interventions.

---

## 4. Evidence-Driven Model Evolution

This section follows the chronological arc of our model-evolution process, which unfolded in three phases driven by iterative dissatisfaction with DGraphFin performance. First, the baseline matrix (Section 4.1) revealed that while graph models consistently outperformed feature-only baselines and TR-GNN led on Elliptic++ TX, all models struggled on DGraphFin with AP below 0.04 — far too low for practical deployment. Second, targeted ablations (Section 4.2) probed whether component toggles, loss functions, depth, or sampling could unlock better performance; they identified promising signals (e.g., sum aggregation, focal loss on Elliptic++) but no single change reliably improved DGraphFin. Third, recognizing that the problem was structural rather than parametric, we designed a gated one-at-a-time (OAT) optimization study (Section 4.3) that systematically tested ten interventions derived from a code-level bottleneck analysis. This disciplined process — screen on one seed, confirm on three seeds, build cumulatively — produced the winning preset (reverse edges + sum aggregation) that was then validated in the standard pipeline (Section 4.4) and frozen as the final architecture (Section 4.5). Section 4.6 consolidates the final performance landscape across all models, datasets, and metrics.

### 4.1 Baseline Matrix (5 Models × 4 Configurations)

The starting performance landscape establishes the baseline before any interventions.

Experiment design:
- 5 models evaluated on 4 dataset/split configurations.
- Means and standard deviations over seeds 42, 123, 456.
- AP-first reporting, then AUROC/F1/Recall.

Results (metric-specific tables):

**Table 2. Baseline AP (mean ± std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.2140 ± 0.0112 | 0.2291 ± 0.0059 | 0.0268 ± 0.0001 | 0.0173 ± 0.0002 |
| Deep MLP | 0.3726 ± 0.0707 | 0.3586 ± 0.0389 | 0.0271 ± 0.0002 | 0.0172 ± 0.0001 |
| GraphSAGE | 0.5017 ± 0.0236 | 0.4301 ± 0.0013 | 0.0379 ± 0.0005 | **0.0312 ± 0.0001** |
| R-GCN | 0.5119 ± 0.0192 | 0.4286 ± 0.0022 | **0.0400 ± 0.0009** | 0.0308 ± 0.0007 |
| TR-GNN | **0.5255 ± 0.0042** | **0.4311 ± 0.0163** | 0.0390 ± 0.0004 | 0.0293 ± 0.0004 |

**Table 3. Baseline AUROC (mean ± std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.7007 ± 0.0054 | 0.7959 ± 0.0081 | 0.7210 ± 0.0019 | 0.7476 ± 0.0038 |
| Deep MLP | 0.8011 ± 0.0110 | 0.8374 ± 0.0080 | 0.7243 ± 0.0007 | 0.7498 ± 0.0009 |
| GraphSAGE | 0.8675 ± 0.0037 | 0.9034 ± 0.0004 | 0.7596 ± 0.0012 | **0.7965 ± 0.0004** |
| R-GCN | 0.8826 ± 0.0051 | **0.9038 ± 0.0008** | **0.7652 ± 0.0009** | 0.7959 ± 0.0019 |
| TR-GNN | **0.8856 ± 0.0036** | 0.9019 ± 0.0021 | 0.7597 ± 0.0024 | 0.7963 ± 0.0008 |

**Table 4. Baseline F1 (mean ± std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.3889 ± 0.0184 | 0.4014 ± 0.0090 | 0.0566 ± 0.0008 | 0.0363 ± 0.0019 |
| Deep MLP | 0.3361 ± 0.0485 | 0.3939 ± 0.0086 | 0.0580 ± 0.0002 | 0.0370 ± 0.0018 |
| GraphSAGE | 0.4531 ± 0.0395 | 0.4648 ± 0.0022 | 0.0809 ± 0.0008 | **0.0726 ± 0.0035** |
| R-GCN | **0.4713 ± 0.0216** | 0.4655 ± 0.0026 | **0.0867 ± 0.0039** | 0.0724 ± 0.0015 |
| TR-GNN | 0.4612 ± 0.0080 | **0.4671 ± 0.0019** | 0.0848 ± 0.0020 | 0.0705 ± 0.0012 |

**Table 5. Baseline Recall@100 (mean ± std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.0596 ± 0.0220 | 0.0069 ± 0.0008 | 0.0023 ± 0.0002 | 0.0013 ± 0.0007 |
| Deep MLP | 0.1765 ± 0.0434 | 0.0035 ± 0.0035 | 0.0029 ± 0.0011 | 0.0025 ± 0.0007 |
| GraphSAGE | 0.2255 ± 0.0106 | 0.0227 ± 0.0006 | 0.0026 ± 0.0004 | 0.0041 ± 0.0009 |
| R-GCN | 0.2320 ± 0.0064 | **0.0233 ± 0.0000** | **0.0039 ± 0.0011** | 0.0041 ± 0.0003 |
| TR-GNN | **0.2337 ± 0.0050** | 0.0204 ± 0.0019 | **0.0039 ± 0.0004** | **0.0047 ± 0.0009** |

**Table 6. Baseline Recall@1000 (mean ± std).**

| Model | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---|---|---|---|
| MLP | 0.5098 ± 0.0020 | 0.0598 ± 0.0031 | 0.0193 ± 0.0009 | 0.0157 ± 0.0018 |
| Deep MLP | 0.5082 ± 0.0058 | **0.1391 ± 0.0233** | 0.0192 ± 0.0007 | 0.0170 ± 0.0025 |
| GraphSAGE | 0.5556 ± 0.0220 | 0.1161 ± 0.0018 | 0.0334 ± 0.0025 | **0.0431 ± 0.0007** |
| R-GCN | 0.5507 ± 0.0141 | 0.1115 ± 0.0021 | **0.0351 ± 0.0032** | 0.0365 ± 0.0012 |
| TR-GNN | **0.5564 ± 0.0159** | 0.1379 ± 0.0181 | 0.0343 ± 0.0007 | 0.0306 ± 0.0051 |

Curated main visual evidence:

![Figure 5. Elliptic++ TX model comparison.](figures/elliptic_tx_model_comparison.png)

![Figure 6. Elliptic++ Addr model comparison.](figures/elliptic_addr_model_comparison.png)

![Figure 7. DGraphFin official model comparison.](figures/dgraphfin_model_comparison.png)

![Figure 8. DGraphFin temporal model comparison.](figures/dgraphfin_temporal_model_comparison.png)

Key findings:
- Graph structure dominates gains versus feature-only baselines: GraphSAGE, R-GCN, and TR-GNN improve AP over MLP on every configuration, with gains ranging from roughly 1.5x to 2.4x.
- TR-GNN is the strongest model on Elliptic++ TX (AP 0.5255), confirming that temporal-relational message passing adds value when temporal signal is well-structured.
- DGraphFin remains stubbornly low-AP for all models (best: R-GCN at 0.0400 official, GraphSAGE at 0.0312 temporal). Although these values are above the class-prior random AP baseline (~0.013), they are still operationally weak for deployment and motivated the next phase of investigation.

The gap between Elliptic++ and DGraphFin performance suggested that the bottleneck on DGraphFin was not model capacity but something more fundamental: graph sparsity, extreme class imbalance (1.3% fraud), or missing structural signal. Before launching a systematic intervention study, we first needed to understand which TR-GNN design choices were robust and which were fragile.

See full plot set in Appendix B.1 to Appendix B.6.

### 4.2 Ablation Experiments (Components, Loss, Depth, Fanout)

This section probes which core TR-GNN design choices are robust and which are fragile.

Experiment design:
- Seed-42 targeted ablations.
- Families: component toggles (`use_rel`, `use_time`), loss variants, aggregation, depth, and fanout.
- Report AP first, then AUROC.

Results:

**Table 7. Component ablation AP (seed 42).**

| Variant | use_rel | use_time | Elliptic++ TX AP | DGraphFin Official AP |
|---|:---:|:---:|---:|---:|
| TR-GNN full | Yes | Yes | 0.5197 | 0.0393 |
| No time | Yes | No | 0.4950 | **0.0404** |
| No relation | No | Yes | 0.5058 | 0.0384 |
| No both | No | No | **0.5210** | 0.0383 |

**Table 8. Component ablation AUROC (seed 42).**

| Variant | use_rel | use_time | Elliptic++ TX AUROC | DGraphFin Official AUROC |
|---|:---:|:---:|---:|---:|
| TR-GNN full | Yes | Yes | 0.8873 | 0.7564 |
| No time | Yes | No | 0.8799 | **0.7671** |
| No relation | No | Yes | 0.8767 | 0.7608 |
| No both | No | No | **0.8909** | 0.7593 |

**Table 9. Depth/Fanout ablation AP (seed 42).**

| Variant | Elliptic++ TX AP | DGraphFin Official AP |
|---|---:|---:|
| Depth 1 (1-hop) | 0.3315 | 0.0386 |
| Depth 2 (default) | 0.5161 | 0.0399 |
| Depth 3 (3-hop) | **0.5341** | 0.0370 |
| Fanout small [5,5] | 0.5003 | 0.0388 |
| Fanout medium [15,10] (default) | **0.5250** | 0.0350 |
| Fanout large [25,15] | 0.5173 | 0.0381 |

**Table 10. Depth/Fanout ablation AUROC (seed 42).**

| Variant | Elliptic++ TX AUROC | DGraphFin Official AUROC |
|---|---:|---:|
| Depth 1 (1-hop) | 0.8699 | 0.7586 |
| Depth 2 (default) | **0.8987** | **0.7618** |
| Depth 3 (3-hop) | 0.8844 | 0.7497 |
| Fanout small [5,5] | 0.8806 | 0.7585 |
| Fanout medium [15,10] (default) | 0.8875 | 0.7444 |
| Fanout large [25,15] | 0.8919 | 0.7555 |

**Table 10A. Complete ablation inventory (seed 42 AP).**

| Ablation family | Variant | Elliptic++ TX AP | DGraphFin Official AP |
|---|---|---:|---:|
| Component | `ablation_no_time` | 0.4950 | 0.0404 |
| Component | `ablation_no_relation` | 0.5058 | 0.0384 |
| Component | `ablation_no_both` | 0.5210 | 0.0383 |
| Loss | `ablation_focal` | 0.5588 | 0.0361 |
| Loss + component | `ablation_focal_no_time` | 0.4861 | 0.0369 |
| Loss + component | `ablation_focal_no_relation` | 0.5531 | 0.0357 |
| Loss + component | `ablation_focal_no_both` | 0.4447 | 0.0351 |
| Aggregation | `ablation_sum_aggr` | 0.5364 | 0.0414 |
| Depth | `ablation_depth_1` | 0.3315 | 0.0386 |
| Depth | `ablation_depth_2` | 0.5161 | 0.0399 |
| Depth | `ablation_depth_3` | 0.5341 | 0.0370 |
| Fanout | `ablation_fanout_small` | 0.5003 | 0.0388 |
| Fanout | `ablation_fanout_medium` | 0.5250 | 0.0350 |
| Fanout | `ablation_fanout_large` | 0.5173 | 0.0381 |

Curated ablation visuals:

![Figure 9. Elliptic++ TX ablation AP deltas.](figures/elliptic_tx_ablation_deltas.png)

![Figure 10. DGraphFin ablation AP deltas.](figures/dgraphfin_ablation_deltas.png)

Key findings:
- No single local toggle consistently fixed DGraphFin AP. The best ablation improvement was `sum_aggr` at +0.0024 AP over baseline — a marginal gain within single-seed noise.
- On Elliptic++ TX, focal loss and depth-3 showed promise (AP 0.5588 and 0.5341 vs. 0.5200 baseline), suggesting that TR-GNN has headroom on well-structured graphs.
- The contrast reinforced our hypothesis: DGraphFin's problem was not parameter tuning but structural — the model needed better signal propagation pathways, not different loss functions or deeper layers.

**Focal loss asymmetry.** The divergent focal-loss behavior across datasets has a topological explanation. Elliptic++ TX has a 9.8% fraud rate distributed across 49 fragmented connected components (Section 2.2, Table 1A), so positive examples appear in many local neighborhoods and focal loss can effectively concentrate gradient on hard boundary cases, yielding +7.5% relative AP. DGraphFin at 1.3% fraud with uniform sparse connectivity (median degree 2, edge/node ratio 1.16) means the baseline positive signal reaching any node is already extremely weak; focal reweighting shifts the decision boundary without improving the underlying ranking, producing a -8.1% relative AP drop. This asymmetry confirms that loss calibration is only effective when graph-level signal propagation is already adequate.

**Depth interaction.** Depth 3 helps Elliptic++ TX (AP 0.5341 vs 0.5161 at depth 2) because the fragmented component structure means extended receptive fields can still gather useful local context without reaching uninformative distant nodes. On DGraphFin, where median degree is 2 and P99 degree is 8, a third hop mostly pulls in uninformative or redundant neighbors, leading to over-smoothing (AP 0.0370 vs 0.0399 at depth 2). This observation motivated the OAT study's focus on graph-construction interventions (reverse edges, aggregation) rather than depth tuning.

This conclusion motivated a shift from ad-hoc ablations to a disciplined, gated intervention study. Rather than guessing which combination might work, we designed a systematic one-at-a-time (OAT) process with explicit promotion rules, multi-seed confirmation, and cumulative interaction testing. The ten interventions tested in the OAT study (Section 4.3) were derived from a code-level bottleneck analysis documented in `docs/hypotesis.md`, spanning seven hypothesis categories from temporal encoding quality to missing graph signal.

Ablations were run on Elliptic++ TX and DGraphFin Official only (seed 42). DGraphFin Temporal ablation data was not collected in this phase; the consistent patterns across the two evaluated configurations motivated proceeding directly to the OAT study.

See full plot set in Appendix B.1 to Appendix B.6.

### 4.3 One-at-a-Time Optimization Study on DGraphFin

The OAT study tests which interventions survive gated promotion under both the official and temporal splits.

Experiment design:
- Study config: `configs/studies/dgraphfin_oat.yaml`.
- Screen stage: seed 42.
- Confirm stage: seeds 42, 123, 456.
- Primary metric AP, tie-break Recall@100.
- Screen promotion rule: official dAP >= -0.0005.
- Confirm keep rules: official dAP >= +0.0010, official seed wins >= 2/3, temporal dAP >= -0.0005.

```mermaid
flowchart LR
    A["Intervention proposal"] --> B["Screen stage<br/>Seed 42"];
    B --> C{"Pass screen gate?"};
    C -- No --> X["Drop"];
    C -- Yes --> D["Confirm stage<br/>Seeds 42,123,456"];
    D --> E{"Pass keep gates?"};
    E -- No --> Y["Do not keep"];
    E -- Yes --> F["Cumulative greedy path"];
    F --> G["Promoted preset"];
```

**Figure 11.** OAT decision flow used to move from intervention candidates to promoted preset.

Baseline means used in study:
- Screen baseline AP: official 0.0402, temporal 0.0281.
- Confirm baseline AP: official 0.0388, temporal 0.0292.

Interventions were derived from a systematic code-level analysis of seven bottleneck categories (H1–H7) documented in `docs/hypotesis.md`. Each intervention targets a specific hypothesis about why baseline performance is limited on DGraphFin.

**Table 11. Intervention catalog with hypothesis mapping.**

| ID | Intervention | Hypothesis | Goal | Expected bottleneck addressed |
|---|---|---|---|---|
| I00 | `sum_aggr` | H2, H6 | Preserve neighborhood mass signal | Mean aggregation may over-normalize high-activity nodes |
| I01 | `focal_class_alpha` | H3 | Emphasize hard minority examples | Class imbalance underweights fraud errors |
| I02 | `class_balanced_ce` | H3 | Reweight by effective class counts | Static inverse-frequency weights may be miscalibrated |
| I03 | `balanced_pos_sampler` | H3 | Increase positive exposure per batch | Sparse positives may be under-sampled |
| I04 | `feature_scale_missing` | H5 | Normalize features + encode missingness | Feature scale mismatch and masked values |
| I05 | `relative_time_encoding` | H1 | Inject delta-time context | Absolute bins may miss temporal drift patterns |
| I06 | `quantile_time_bins` | H1 | Balance time-bin occupancy | Uniform bins may waste capacity on sparse periods |
| I07 | `causal_eval_mode` | H4 | Align eval with causal constraints | Non-causal leakage concerns |
| I08 | `attn_trgnn_layer` | H2 | Adaptive neighbor weighting | Mean/sum may underweight salient neighbors |
| I09 | `reverse_edges_relid` | H7 | Add reverse reachability with typed direction | Directed graph may hide reciprocal flow patterns |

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

![Figure 12. Screen-stage official AP deltas by intervention.](figures/screen_official_ap_delta.png)

**Table 13. Confirm-stage AP deltas (seeds 42,123,456).**

| Intervention | Confirm dAP Official | Confirm dAP Temporal | Keep |
|---|---:|---:|:---:|
| I00_sum_aggr | +0.0027 | +0.0012 | Yes |
| I04_feature_scale_missing | +0.0006 | +0.0004 | No |
| I05_relative_time_encoding | +0.0060 | +0.0039 | Yes |
| I08_attn_trgnn_layer | +0.0014 | +0.0000 | Yes |
| I09_reverse_edges_relid | +0.0144 | +0.0143 | Yes |

![Figure 13. Confirm-stage official AP deltas by intervention.](figures/confirm_official_ap_delta.png)

![Figure 14. Confirm-stage temporal AP deltas by intervention.](figures/confirm_temporal_ap_delta.png)

**Table 14. Cumulative greedy AP deltas.**

| Step | Candidate | Incremental dAP Official | Incremental dAP Temporal | Accepted | Cumulative label |
|---:|---|---:|---:|:---:|---|
| 1 | I09_reverse_edges_relid | +0.0153 | +0.0142 | Yes | I09_reverse_edges_relid |
| 2 | I05_relative_time_encoding | -0.0001 | -0.0004 | No | I09_reverse_edges_relid |
| 3 | I00_sum_aggr | +0.0016 | +0.0008 | Yes | I09_reverse_edges_relid+I00_sum_aggr |
| 4 | I08_attn_trgnn_layer | -0.0016 | -0.0006 | No | I09_reverse_edges_relid+I00_sum_aggr |

![Figure 15. Cumulative incremental AP path.](figures/cumulative_incremental_ap.png)

The final promoted preset is `I09_reverse_edges_relid + I00_sum_aggr`, driven by directional reachability and aggregation semantics. Section 4.4 validates whether these gains transfer to the standard pipeline.

### 4.4 External Validation of Promoted Presets

This section tests whether study-selected gains reproduce outside the study orchestration path.

Experiment design:
- Standard pipeline run:

`uv run python scripts/run_all.py --configs configs/dgraphfin_promoted.yaml configs/dgraphfin_temporal_promoted.yaml --seeds 42 123 456 --skip-download`

- Compare initial vs promoted metrics.

Results:

**Table 15. AP before vs after promoted presets by model (mean ± std).**

| Model | Official AP Initial | Official AP Promoted | Official dAP | Temporal AP Initial | Temporal AP Promoted | Temporal dAP |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0268 ± 0.0001 | 0.0268 ± 0.0001 | +0.0000 | 0.0173 ± 0.0002 | 0.0173 ± 0.0002 | +0.0000 |
| Deep MLP | 0.0271 ± 0.0002 | 0.0271 ± 0.0002 | +0.0000 | 0.0172 ± 0.0001 | 0.0172 ± 0.0001 | +0.0000 |
| GraphSAGE | 0.0379 ± 0.0005 | 0.0427 ± 0.0004 | +0.0048 | 0.0312 ± 0.0001 | 0.0345 ± 0.0008 | +0.0033 |
| R-GCN | 0.0400 ± 0.0009 | 0.0529 ± 0.0006 | +0.0128 | 0.0308 ± 0.0007 | 0.0436 ± 0.0009 | +0.0128 |
| TR-GNN | 0.0390 ± 0.0004 | 0.0561 ± 0.0004 | +0.0171 | 0.0293 ± 0.0004 | 0.0440 ± 0.0003 | +0.0147 |

**Table 16. AUROC before vs after promoted presets by model (mean ± std).**

| Model | Official AUROC Initial | Official AUROC Promoted | Official dAUROC | Temporal AUROC Initial | Temporal AUROC Promoted | Temporal dAUROC |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.7210 ± 0.0019 | 0.7210 ± 0.0019 | +0.0000 | 0.7476 ± 0.0038 | 0.7476 ± 0.0038 | +0.0000 |
| Deep MLP | 0.7243 ± 0.0007 | 0.7243 ± 0.0007 | +0.0000 | 0.7498 ± 0.0009 | 0.7498 ± 0.0009 | +0.0000 |
| GraphSAGE | 0.7596 ± 0.0012 | 0.7808 ± 0.0012 | +0.0212 | 0.7965 ± 0.0004 | 0.8069 ± 0.0037 | +0.0104 |
| R-GCN | 0.7652 ± 0.0009 | 0.8103 ± 0.0007 | +0.0451 | 0.7959 ± 0.0019 | 0.8381 ± 0.0017 | +0.0422 |
| TR-GNN | 0.7597 ± 0.0024 | 0.8276 ± 0.0034 | +0.0679 | 0.7963 ± 0.0008 | 0.8542 ± 0.0037 | +0.0579 |

**Table 17. F1 before vs after promoted presets by model (mean ± std).**

| Model | Official F1 Initial | Official F1 Promoted | Official dF1 | Temporal F1 Initial | Temporal F1 Promoted | Temporal dF1 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0566 ± 0.0008 | 0.0566 ± 0.0008 | +0.0000 | 0.0363 ± 0.0019 | 0.0363 ± 0.0019 | +0.0000 |
| Deep MLP | 0.0580 ± 0.0002 | 0.0580 ± 0.0002 | +0.0000 | 0.0370 ± 0.0018 | 0.0370 ± 0.0018 | +0.0000 |
| GraphSAGE | 0.0809 ± 0.0008 | 0.0860 ± 0.0012 | +0.0051 | 0.0726 ± 0.0035 | 0.0830 ± 0.0012 | +0.0104 |
| R-GCN | 0.0867 ± 0.0039 | 0.1003 ± 0.0017 | +0.0136 | 0.0724 ± 0.0015 | 0.0936 ± 0.0032 | +0.0212 |
| TR-GNN | 0.0848 ± 0.0020 | 0.1061 ± 0.0017 | +0.0212 | 0.0705 ± 0.0012 | 0.0928 ± 0.0005 | +0.0223 |

**Table 18. Recall@100 before vs after promoted presets by model (mean ± std).**

| Model | Official R@100 Initial | Official R@100 Promoted | Official dR@100 | Temporal R@100 Initial | Temporal R@100 Promoted | Temporal dR@100 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0023 ± 0.0002 | 0.0023 ± 0.0002 | +0.0000 | 0.0013 ± 0.0007 | 0.0013 ± 0.0007 | +0.0000 |
| Deep MLP | 0.0029 ± 0.0011 | 0.0029 ± 0.0011 | +0.0000 | 0.0025 ± 0.0007 | 0.0025 ± 0.0007 | +0.0000 |
| GraphSAGE | 0.0026 ± 0.0004 | 0.0042 ± 0.0002 | +0.0016 | 0.0041 ± 0.0009 | 0.0045 ± 0.0009 | +0.0004 |
| R-GCN | 0.0039 ± 0.0011 | 0.0063 ± 0.0010 | +0.0024 | 0.0041 ± 0.0003 | 0.0063 ± 0.0013 | +0.0021 |
| TR-GNN | 0.0039 ± 0.0004 | 0.0066 ± 0.0008 | +0.0027 | 0.0047 ± 0.0009 | 0.0057 ± 0.0015 | +0.0011 |

**Table 19. Recall@1000 before vs after promoted presets by model (mean ± std).**

| Model | Official R@1000 Initial | Official R@1000 Promoted | Official dR@1000 | Temporal R@1000 Initial | Temporal R@1000 Promoted | Temporal dR@1000 |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.0193 ± 0.0009 | 0.0193 ± 0.0009 | +0.0000 | 0.0157 ± 0.0018 | 0.0157 ± 0.0018 | +0.0000 |
| Deep MLP | 0.0192 ± 0.0007 | 0.0192 ± 0.0007 | +0.0000 | 0.0170 ± 0.0025 | 0.0170 ± 0.0025 | +0.0000 |
| GraphSAGE | 0.0334 ± 0.0025 | 0.0345 ± 0.0009 | +0.0011 | 0.0431 ± 0.0007 | 0.0429 ± 0.0012 | -0.0002 |
| R-GCN | 0.0351 ± 0.0032 | 0.0454 ± 0.0005 | +0.0103 | 0.0365 ± 0.0012 | 0.0499 ± 0.0038 | +0.0134 |
| TR-GNN | 0.0343 ± 0.0007 | 0.0437 ± 0.0030 | +0.0095 | 0.0306 ± 0.0051 | 0.0444 ± 0.0011 | +0.0138 |

Curated promoted visuals:

![Figure 16. DGraphFin promoted official model comparison.](figures/dgraphfin_promoted_model_comparison.png)

![Figure 17. DGraphFin promoted temporal model comparison.](figures/dgraphfin_temporal_promoted_model_comparison.png)

![Figure 17A. DGraphFin AP before vs after promoted preset by model.](figures/dgraphfin_before_after_ap.png)

**Figure 17A.** Grouped bar chart showing baseline versus promoted AP for all models on both DGraphFin splits. Delta annotations show absolute AP gains. MLP and Deep MLP are unchanged (no graph structure); graph models improve monotonically with TR-GNN showing the largest gain.

Consistency check:
- Study cumulative TR-GNN AP: official 0.0556, temporal 0.0442.
- External promoted TR-GNN AP: official 0.0561, temporal 0.0440.

Promoted gains transfer from study runner to standard pipeline. Improvements apply to graph models broadly, not feature-only models. The strongest and most consistent promoted gains are on R-GCN and TR-GNN, with TR-GNN as the final top AP model on both splits.

See full promoted plot set in Appendix B.5 and Appendix B.6.

### 4.5 Final Architecture Freeze and Adopted Configuration

The final architecture delta from baseline to promoted TR-GNN consists of two changes.

```mermaid
flowchart LR
    A[Baseline TR-GNN] --> B[+ I09 reverse_edges_relid]
    B --> C[+ I00 sum_aggr]
    C --> D[Promoted TR-GNN preset]
    D --> E[configs/dgraphfin_promoted.yaml]
    D --> F[configs/dgraphfin_temporal_promoted.yaml]
```

**Figure 18.** Final architecture delta map from baseline to promoted preset.

Frozen settings:
- `dataset.add_reverse_edges = true`
- `model.aggr = sum`

This freeze closes the evidence loop and feeds the interpretation in Section 5.

### 4.6 Consolidated Final Performance Summary

This section consolidates the final performance landscape across all models, datasets, and metrics after the full model-evolution process.

Rather than repeating all per-metric tables here, the final landscape can be reconstructed from earlier sections: Elliptic++ results are unchanged from the baseline (Tables 2–6); DGraphFin promoted results by model and metric appear in Tables 15–19. The table below summarizes the net TR-GNN improvement from the OAT-promoted preset. The complete ablation inventory appears in Table 10A.

**Table 20. OAT promoted preset — TR-GNN improvement summary.**

| Split | Metric | Baseline | Promoted | Delta | Relative gain |
|---|---|---:|---:|---:|---:|
| Official | AP | 0.0390 | 0.0561 | +0.0171 | +43.8% |
| Official | AUROC | 0.7597 | 0.8276 | +0.0679 | +8.9% |
| Official | F1 | 0.0848 | 0.1061 | +0.0212 | +25.0% |
| Official | Recall@100 | 0.0039 | 0.0066 | +0.0027 | +69.2% |
| Official | Recall@1000 | 0.0343 | 0.0437 | +0.0095 | +27.7% |
| Temporal | AP | 0.0293 | 0.0440 | +0.0147 | +50.2% |
| Temporal | AUROC | 0.7963 | 0.8542 | +0.0579 | +7.3% |
| Temporal | F1 | 0.0705 | 0.0928 | +0.0223 | +31.6% |
| Temporal | Recall@100 | 0.0047 | 0.0057 | +0.0011 | +23.4% |
| Temporal | Recall@1000 | 0.0306 | 0.0444 | +0.0138 | +45.1% |

Summary of final landscape:
- **TR-GNN is the top-AP model on all four dataset configurations** after the promoted preset is applied to DGraphFin. It also leads AUROC on 3 of 4 configurations (R-GCN is highest on Elliptic++ Addr), confirming strong ranking quality from temporal-relational message passing.
- **R-GCN is competitive or better on threshold-dependent metrics** (F1, Recall@100, Recall@1000) on DGraphFin, likely because its relation-specific weight matrices produce sharper decision boundaries even if ranking quality (AP/AUROC) is lower.
- **The OAT-promoted preset benefits all graph models**, not just TR-GNN. GraphSAGE, R-GCN, and TR-GNN all improve under reverse edges + sum aggregation, while MLP and Deep MLP are unaffected (as expected, since they do not use graph structure).
- **The largest relative gains are on DGraphFin Temporal** (TR-GNN AP +50.2%), demonstrating that the promoted preset generalizes across split strategies and does not overfit to the official split used during intervention screening.

---

## 5. Discussion

### 5.1 Why the winning changes likely worked

`I09_reverse_edges_relid` was the largest single gain (+0.0153 incremental official dAP) because it expanded directed reachability while preserving direction semantics through distinct relation IDs. In DGraphFin, edges are directed user-user relations; adding reverse edges lets the model encode incoming relational context in addition to outgoing context. This is semantically meaningful for fraud detection because asymmetric interaction patterns are partially hidden under forward-only message passing.

`I00_sum_aggr` added incremental gains after `I09` (+0.0016 official dAP), consistent with preserving neighborhood cardinality signals. Under mean aggregation, a node with 50 neighbors and a node with 2 neighbors produce same-scale messages, losing a degree signal known to differentiate fraudsters. The DGraphFin paper [3] Figure 2(a) shows that fraudster out-degree distributions differ from normal nodes. Sum aggregation preserves this neighborhood mass information.

`I05_relative_time_encoding` and `I08_attn_trgnn_layer` were individually useful in confirm stage (dAP +0.0060 and +0.0014, respectively) but did not survive cumulative combination with `I09+I00`. This suggests that reverse edges already capture much of the temporal and attention-based signal that these interventions target independently.

### 5.2 Why some interventions underperformed

The class-imbalance interventions (I01, I02, I03) all failed the screen stage. `I01_focal_class_alpha` and `I03_balanced_pos_sampler` reduced AP substantially (dAP -0.0134 and -0.0127), likely due to calibration shift and excess false positives under extreme imbalance. This suggests that at 1.3% fraud rate with 2.5M background nodes, the bottleneck is not loss calibration but graph-level signal propagation. The graph-construction change (I09) produced 10× the gain of any loss-side intervention.

`I02_class_balanced_ce`, `I06_quantile_time_bins`, and `I07_causal_eval_mode` produced weak or negative official deltas. `I04_feature_scale_missing` was stable but below the keep threshold in confirm stage (official dAP +0.0006, below the +0.0010 gate).

### 5.3 Comparison to published benchmarks

The most informative external reference point is the DGraphFin paper [3], which reports supervised results on the same graph but with different evaluation methodology:

**Table 21. DGraphFin comparison to published benchmark.**

| Method | Split | Edges | AP | AUC |
|---|---|---|---:|---:|
| TGAT (Huang et al. [3]) | Random 70/15/15 | Undirected | 0.044 | 0.792 |
| TR-GNN (ours, promoted) | Official masks | Directed + reverse | 0.056 | 0.828 |
| TR-GNN (ours, baseline) | Official masks | Directed only | 0.039 | 0.760 |

Because the splits and graph construction differ, this is not a direct apples-to-apples comparison; the result should be interpreted as competitive evidence under our evaluation protocol rather than a definitive state-of-the-art claim. However, the comparison is structurally informative: the DGraphFin paper's undirected edges implicitly double reachability by allowing message flow in both directions on every edge, which is conceptually similar to our typed reverse-edge intervention (I09). Our AP advantage over their TGAT result may stem from preserving directionality via separate relation IDs rather than collapsing to undirected — each direction carries distinct semantics (e.g., "sent funds to" versus "received funds from"), which undirected edges conflate. The baseline TR-GNN without reverse edges (AP 0.039) falls below their TGAT, consistent with the hypothesis that bidirectional reachability — whether via undirected edges or typed reverse edges — is a prerequisite for competitive performance on this graph.

On Elliptic++, Weber et al. [1] reported GCN-based results on the original Elliptic dataset. Our TR-GNN AP of 0.5255 on the temporal split of the extended Elliptic++ TX dataset demonstrates strong temporal-relational modeling, though the dataset extension makes direct comparison to Weber et al.'s numbers imprecise.

### 5.4 Limitations and risk

- Only two dataset families were evaluated. Generalization to other financial graph benchmarks is not established.
- DGraphFin remains low-absolute AP even after promotion (0.0561 best). This reflects the fundamental difficulty of the dataset — 1.3% fraud rate, 49.9% features missing (encoded as -1), 2.5M unlabeled background nodes — rather than model failure.
- No formal significance tests beyond multi-seed stability checks. The three-seed protocol controls for initialization noise but does not constitute a statistical hypothesis test.
- The OAT process tests first-order effects and greedy pairwise interactions but cannot explore the full combinatorial space. Higher-order interactions (e.g., I05+I08 without I09) remain untested.
- All experiments use transductive evaluation on static graph snapshots. Truly streaming deployment would require online adaptation and temporal edge filtering not tested here.

### 5.5 Methodological contribution

The OAT screen → confirm → cumulative protocol is a reusable blueprint for systematic GNN improvement. It controls for single-seed noise (screen uses one seed, confirm requires 3-seed consistency), requires cross-split robustness (official and temporal must both pass gates), and greedily tests interactions before freezing. This produces auditable decisions with explicit gate thresholds rather than ad-hoc tuning, and the full decision trace is serialized in `results/studies/dgraphfin_oat/decisions.json`.

### 5.6 Ethical Considerations

Fraud detection models operate in a domain where errors have direct consequences for individuals. At DGraphFin's 1.3% fraud prevalence, even our best model (AP 0.056) produces a substantial number of false positives at any operationally useful recall level. Deployment of such a system requires human-in-the-loop review rather than automated action, and threshold selection must explicitly trade off false-positive burden against fraud-detection coverage.

Both datasets use anonymized or pseudonymized data. Elliptic++ is derived from public Bitcoin blockchain transactions with no personal identifiers; DGraphFin uses anonymized node features with no demographic or personally identifiable information [10]. Neither dataset includes protected attributes (age, gender, ethnicity), so protected-group fairness analysis is not feasible with the available data. However, the labels in both datasets reflect historical enforcement or reporting decisions, which may embed existing biases in what gets flagged as fraud. Any deployment should monitor for disparate impact using external metadata not available in these research datasets.

### 5.7 Future Work

Several directions could extend this work:

- **Higher-order OAT interaction testing.** The greedy cumulative path tests pairwise interactions but cannot explore the full combinatorial space. Factorial or Bayesian optimization approaches could uncover synergistic intervention combinations missed by the OAT protocol.
- **Redesigned attention mechanism.** The attention-based TR-GNN layer (I08) did not survive cumulative combination with reverse edges, suggesting that the current attention formulation may not properly handle the doubled edge set. A direction-aware attention mechanism could address this.
- **Additional fraud graph benchmarks.** Evaluating on YelpChi, Amazon fraud, and other public fraud datasets would test the generality of both TR-GNN and the OAT methodology beyond the two dataset families studied here.
- **Streaming temporal evaluation.** All experiments use static graph snapshots with transductive evaluation. A streaming protocol with online edge arrival and temporal masking would better reflect deployment conditions.
- **Causal edge masking during graph construction.** The current pipeline uses all edges for message passing regardless of temporal ordering. Enforcing strict causal constraints during graph construction (not just evaluation) could improve temporal split performance and better validate temporal modeling claims.

---

## 6. Conclusion and Reproducibility

This study demonstrates two connected outcomes. First, the baseline matrix (Section 4.1) and ablation evidence (Section 4.2) showed that graph structure is the primary source of fraud-detection performance, but that local parameter changes could not resolve DGraphFin's low-AP regime. Second, recognizing the bottleneck as structural rather than parametric, the OAT optimization loop (Section 4.3) systematically tested ten hypothesis-driven interventions and identified reverse edges + sum aggregation as the winning combination. The promoted preset (Section 4.4) improved TR-GNN AP from 0.0390 to 0.0561 on the official split (+43.8%) and from 0.0293 to 0.0440 on the temporal split (+50.2%), with gains reproduced in the standard pipeline. The consolidated performance summary (Section 4.6) confirms that TR-GNN is the top-AP model on all four dataset configurations.

The value of this work is therefore dual: a temporal-relational message-passing architecture that leads on ranking quality (AP, AUROC), and a decision-driven OAT methodology that reliably converts experimental findings into stable, auditable model improvements.

Final TR-GNN result:
- Official AP: 0.0390 → 0.0561 (+0.0171, +43.8%)
- Temporal AP: 0.0293 → 0.0440 (+0.0147, +50.2%)

Model-agnostic impact:
- GraphSAGE and R-GCN also improve substantially under promoted presets (R-GCN official AP: +0.0128, temporal: +0.0128).
- MLP and Deep MLP remain unchanged (no graph structure to benefit from).

Operational recommendation:
1. Start from graph message passing as baseline capability.
2. Use gated intervention flow (screen → confirm → cumulative).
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

## Appendix A: Per-Seed Metric Breakdowns

This appendix provides per-seed values underlying the mean ± std tables in Sections 4.1 and 4.4. Main-body tables report aggregated statistics; this appendix enables inspection of individual seed variability.

### A.1 Per-Seed Baseline AP

**Table A1. Baseline AP by model, seed, and dataset configuration.**

| Model | Seed | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|---:|
| MLP | 42 | 0.2293 | 0.2322 | 0.0268 | 0.0175 |
| MLP | 123 | 0.2101 | 0.2209 | 0.0269 | 0.0171 |
| MLP | 456 | 0.2026 | 0.2342 | 0.0267 | 0.0173 |
| Deep MLP | 42 | 0.3173 | 0.3232 | 0.0272 | 0.0173 |
| Deep MLP | 123 | 0.4724 | 0.4128 | 0.0273 | 0.0171 |
| Deep MLP | 456 | 0.3281 | 0.3398 | 0.0268 | 0.0173 |
| GraphSAGE | 42 | 0.4690 | 0.4282 | 0.0378 | 0.0313 |
| GraphSAGE | 123 | 0.5125 | 0.4311 | 0.0374 | 0.0310 |
| GraphSAGE | 456 | 0.5237 | 0.4310 | 0.0386 | 0.0313 |
| R-GCN | 42 | 0.4854 | 0.4317 | 0.0403 | 0.0317 |
| R-GCN | 123 | 0.5301 | 0.4270 | 0.0388 | 0.0308 |
| R-GCN | 456 | 0.5202 | 0.4272 | 0.0410 | 0.0298 |
| TR-GNN | 42 | 0.5197 | 0.4109 | 0.0393 | 0.0292 |
| TR-GNN | 123 | 0.5298 | 0.4315 | 0.0391 | 0.0298 |
| TR-GNN | 456 | 0.5270 | 0.4509 | 0.0384 | 0.0288 |

### A.2 Per-Seed Baseline AUROC

**Table A2. Baseline AUROC by model, seed, and dataset configuration.**

| Model | Seed | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|---:|
| MLP | 42 | 0.6935 | 0.7895 | 0.7220 | 0.7501 |
| MLP | 123 | 0.7064 | 0.7908 | 0.7227 | 0.7422 |
| MLP | 456 | 0.7022 | 0.8073 | 0.7183 | 0.7505 |
| Deep MLP | 42 | 0.7857 | 0.8277 | 0.7242 | 0.7499 |
| Deep MLP | 123 | 0.8109 | 0.8374 | 0.7253 | 0.7487 |
| Deep MLP | 456 | 0.8067 | 0.8472 | 0.7235 | 0.7509 |
| GraphSAGE | 42 | 0.8719 | 0.9031 | 0.7594 | 0.7970 |
| GraphSAGE | 123 | 0.8677 | 0.9032 | 0.7582 | 0.7963 |
| GraphSAGE | 456 | 0.8629 | 0.9040 | 0.7612 | 0.7963 |
| R-GCN | 42 | 0.8754 | 0.9049 | 0.7650 | 0.7986 |
| R-GCN | 123 | 0.8858 | 0.9032 | 0.7663 | 0.7947 |
| R-GCN | 456 | 0.8867 | 0.9031 | 0.7641 | 0.7944 |
| TR-GNN | 42 | 0.8873 | 0.8996 | 0.7564 | 0.7970 |
| TR-GNN | 123 | 0.8807 | 0.9016 | 0.7620 | 0.7953 |
| TR-GNN | 456 | 0.8889 | 0.9047 | 0.7607 | 0.7967 |

### A.3 Per-Seed Baseline F1

**Table A3. Baseline F1 by model, seed, and dataset configuration.**

| Model | Seed | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|---:|
| MLP | 42 | 0.4004 | 0.4142 | 0.0561 | 0.0388 |
| MLP | 123 | 0.4033 | 0.3944 | 0.0559 | 0.0344 |
| MLP | 456 | 0.3630 | 0.3957 | 0.0576 | 0.0355 |
| Deep MLP | 42 | 0.2847 | 0.3886 | 0.0578 | 0.0383 |
| Deep MLP | 123 | 0.3222 | 0.3871 | 0.0583 | 0.0344 |
| Deep MLP | 456 | 0.4012 | 0.4060 | 0.0579 | 0.0382 |
| GraphSAGE | 42 | 0.4226 | 0.4658 | 0.0801 | 0.0706 |
| GraphSAGE | 123 | 0.4278 | 0.4618 | 0.0820 | 0.0775 |
| GraphSAGE | 456 | 0.5088 | 0.4667 | 0.0805 | 0.0697 |
| R-GCN | 42 | 0.4785 | 0.4691 | 0.0880 | 0.0744 |
| R-GCN | 123 | 0.4420 | 0.4643 | 0.0815 | 0.0719 |
| R-GCN | 456 | 0.4934 | 0.4631 | 0.0907 | 0.0709 |
| TR-GNN | 42 | 0.4671 | 0.4678 | 0.0876 | 0.0721 |
| TR-GNN | 123 | 0.4666 | 0.4691 | 0.0841 | 0.0699 |
| TR-GNN | 456 | 0.4498 | 0.4645 | 0.0828 | 0.0694 |

### A.4 Per-Seed Baseline Recall@100

**Table A4. Baseline Recall@100 by model, seed, and dataset configuration.**

| Model | Seed | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|---:|
| MLP | 42 | 0.0907 | 0.0061 | 0.0021 | 0.0021 |
| MLP | 123 | 0.0466 | 0.0079 | 0.0021 | 0.0011 |
| MLP | 456 | 0.0417 | 0.0068 | 0.0026 | 0.0005 |
| Deep MLP | 42 | 0.1422 | 0.0014 | 0.0039 | 0.0032 |
| Deep MLP | 123 | 0.2377 | 0.0084 | 0.0034 | 0.0027 |
| Deep MLP | 456 | 0.1495 | 0.0007 | 0.0013 | 0.0016 |
| GraphSAGE | 42 | 0.2108 | 0.0228 | 0.0021 | 0.0032 |
| GraphSAGE | 123 | 0.2304 | 0.0219 | 0.0030 | 0.0054 |
| GraphSAGE | 456 | 0.2353 | 0.0233 | 0.0026 | 0.0038 |
| R-GCN | 42 | 0.2230 | 0.0233 | 0.0039 | 0.0038 |
| R-GCN | 123 | 0.2377 | 0.0233 | 0.0026 | 0.0043 |
| R-GCN | 456 | 0.2353 | 0.0233 | 0.0052 | 0.0043 |
| TR-GNN | 42 | 0.2328 | 0.0186 | 0.0043 | 0.0059 |
| TR-GNN | 123 | 0.2402 | 0.0193 | 0.0034 | 0.0038 |
| TR-GNN | 456 | 0.2279 | 0.0231 | 0.0039 | 0.0043 |

### A.5 Per-Seed Baseline Recall@1000

**Table A5. Baseline Recall@1000 by model, seed, and dataset configuration.**

| Model | Seed | Elliptic++ TX | Elliptic++ Addr | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|---:|---:|
| MLP | 42 | 0.5074 | 0.0555 | 0.0181 | 0.0145 |
| MLP | 123 | 0.5098 | 0.0615 | 0.0198 | 0.0145 |
| MLP | 456 | 0.5123 | 0.0625 | 0.0202 | 0.0183 |
| Deep MLP | 42 | 0.5123 | 0.1170 | 0.0202 | 0.0204 |
| Deep MLP | 123 | 0.5000 | 0.1713 | 0.0189 | 0.0161 |
| Deep MLP | 456 | 0.5123 | 0.1289 | 0.0185 | 0.0145 |
| GraphSAGE | 42 | 0.5343 | 0.1147 | 0.0314 | 0.0424 |
| GraphSAGE | 123 | 0.5466 | 0.1149 | 0.0318 | 0.0429 |
| GraphSAGE | 456 | 0.5858 | 0.1186 | 0.0370 | 0.0440 |
| R-GCN | 42 | 0.5343 | 0.1140 | 0.0357 | 0.0360 |
| R-GCN | 123 | 0.5686 | 0.1088 | 0.0310 | 0.0381 |
| R-GCN | 456 | 0.5490 | 0.1116 | 0.0387 | 0.0354 |
| TR-GNN | 42 | 0.5490 | 0.1123 | 0.0340 | 0.0247 |
| TR-GNN | 123 | 0.5417 | 0.1512 | 0.0335 | 0.0370 |
| TR-GNN | 456 | 0.5784 | 0.1501 | 0.0353 | 0.0301 |

### A.6 Per-Seed Promoted AP (DGraphFin only)

**Table A6. Promoted AP by model, seed, and split.**

| Model | Seed | DGraphFin (Official) | DGraphFin (Temporal) |
|---|---:|---:|---:|
| MLP | 42 | 0.0268 | 0.0175 |
| MLP | 123 | 0.0269 | 0.0171 |
| MLP | 456 | 0.0267 | 0.0173 |
| Deep MLP | 42 | 0.0272 | 0.0173 |
| Deep MLP | 123 | 0.0273 | 0.0171 |
| Deep MLP | 456 | 0.0268 | 0.0173 |
| GraphSAGE | 42 | 0.0433 | 0.0352 |
| GraphSAGE | 123 | 0.0422 | 0.0350 |
| GraphSAGE | 456 | 0.0426 | 0.0334 |
| R-GCN | 42 | 0.0531 | 0.0448 |
| R-GCN | 123 | 0.0535 | 0.0431 |
| R-GCN | 456 | 0.0520 | 0.0428 |
| TR-GNN | 42 | 0.0567 | 0.0437 |
| TR-GNN | 123 | 0.0557 | 0.0445 |
| TR-GNN | 456 | 0.0558 | 0.0439 |

### A.7 Per-Seed Promoted AUROC, F1, Recall (TR-GNN, DGraphFin only)

**Table A7. Promoted TR-GNN full metrics by seed and split.**

| Seed | Split | AUROC | F1 | Recall@100 | Recall@1000 |
|---:|---|---:|---:|---:|---:|
| 42 | Official | 0.8306 | 0.1076 | 0.0060 | 0.0439 |
| 123 | Official | 0.8295 | 0.1069 | 0.0060 | 0.0400 |
| 456 | Official | 0.8229 | 0.1037 | 0.0077 | 0.0473 |
| 42 | Temporal | 0.8495 | 0.0926 | 0.0059 | 0.0456 |
| 123 | Temporal | 0.8585 | 0.0935 | 0.0075 | 0.0446 |
| 456 | Temporal | 0.8547 | 0.0922 | 0.0038 | 0.0429 |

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

### B.7 OAT Study Plots

![Figure B33. Screen-stage official AP deltas.](figures/screen_official_ap_delta.png)

![Figure B34. Confirm-stage official AP deltas.](figures/confirm_official_ap_delta.png)

![Figure B35. Confirm-stage temporal AP deltas.](figures/confirm_temporal_ap_delta.png)

![Figure B36. Confirm-stage official Recall@100 deltas.](figures/confirm_official_recall100_delta.png)

![Figure B37. Cumulative incremental AP path.](figures/cumulative_incremental_ap.png)

---

## Appendix C: Study Protocol and Decision Gates

### C.1 OAT Protocol Summary

- Stage 1 (screen): run each intervention with seed 42.
- Stage 2 (confirm): run promoted interventions with seeds 42, 123, 456.
- Stage 3 (cumulative): greedily add confirmed interventions if incremental deltas remain positive under gate rules.

### C.2 Gate Definitions

See Section 4.3 for complete gate definitions and thresholds.

### C.3 Rationale for These Gates

- The screen gate avoids discarding potentially useful interventions due to single-seed noise.
- Confirm gates enforce consistent official improvements while preventing temporal collapse.
- Cumulative stage prevents overfitting by testing interactions before final freeze.

### C.4 Final Promoted Preset

- `I09_reverse_edges_relid + I00_sum_aggr`
- Serialized in:
  - `configs/dgraphfin_promoted.yaml`
  - `configs/dgraphfin_temporal_promoted.yaml`

Note: The Mermaid diagrams in the main text (Figures 1–4, 11, 18) supersede the earlier static PNG architecture diagrams (`model_architectures.png`, `trgnn_detail.png`, `training_pipeline.png`, `ablation_design.png`), which are retained in `docs/figures/` for reference but are not referenced in this report.
