# Project Proposal Delivery

## Team Name
TR-Graph

## Project Title
Temporal-Relational Graph Neural Networks for Financial Fraud Detection

## Project Summary
Financial fraud detection is a hard learning problem because labeled fraud is rare, a large share of nodes are unlabeled, and attacker behavior changes over time. We frame the task as binary node classification on transaction graphs, where each node is predicted as licit or illicit while still allowing unlabeled nodes to contribute through message passing. The project is motivated by a practical need: compliance teams review only a limited number of alerts, so better ranking quality directly improves how many fraud cases are caught under fixed analyst capacity. Graph neural networks are a good fit because fraud patterns are relational and often multi-hop, not just tabular feature anomalies. Our central research question is whether combining relation-type information and temporal information in one model improves fraud detection compared with strong graph and non-graph baselines.

## What You Will Do (Approach)
We will implement and compare a capability ladder of models: MLP and Deep MLP baselines, GraphSAGE, R-GCN, and our TR-GNN architecture design. TR-GNN uses learned relation embeddings and time embeddings in the message function, then performs neighborhood aggregation with residual updates, and we will run controlled ablations (`use_relation`, `use_time`, loss variants, depth, and fanout) to isolate component impact. We will use configuration-driven experiments (`configs/*.yaml`) and the training pipeline (`scripts/run_baselines.py`, `scripts/run_trgnn.py`, `scripts/run_ablations.py`, `scripts/run_all.py`) to keep runs reproducible across seeds. Evaluation will report AP (primary), AUROC, F1, Recall@100, and Recall@1000, with threshold tuning on validation data and multi-seed reporting for stability. Beyond running baseline code, the project emphasizes implementation and analysis of temporal-relational message passing, split strategy effects (official vs temporal), and intervention-level ablation evidence.

## Resources / Related Work & Papers
Prior AML work on Elliptic (Weber et al., 2019) established a widely used transaction-graph benchmark and showed that relational structure is informative, while strong feature-based baselines remained highly competitive in the reported results. GraphSAGE (Hamilton et al., 2017) introduced scalable neighborhood sampling, and R-GCN (Schlichtkrull et al., 2018) added relation-specific transformations that are important for heterogeneous financial edges. Temporal graph models such as TGN (Rossi et al., 2020) and TGAT (Xu et al., 2020) motivate explicit time modeling in dynamic graphs. On DGraph (Huang et al., 2022), commonly referred to as DGraphFin in some code ecosystems, benchmark results indicate the task remains difficult; evaluations often show low AP for temporal baselines such as TGAT under random splits, indicating room for stronger temporal-relational designs and improved evaluation methodology. This project builds on these papers and on Elliptic++ (Elmougy and Liu, 2023) by combining relation and time signals in one architecture and validating improvements through reproducible multi-seed ablations instead of single-run claims.

## Datasets (with Links)
- Elliptic++ (transaction and wallet views): Google Drive dataset folder used by `scripts/download_data.py`  
  https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l
- DGraph official dataset portal:  
  https://dgraph.xinye.com
- DGraphFin Kaggle mirror used by the downloader fallback:  
  https://www.kaggle.com/datasets/gahoiambuj/dgraphfin

We will use these existing public datasets only and will not create or manually annotate a new dataset.

## List Your Group Members
- Gustavo Rubim
- Michael Keading

## References
- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., and Leiserson, C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.
- Hamilton, W. L., Ying, Z., and Leskovec, J. (2017). Inductive Representation Learning on Large Graphs (GraphSAGE).
- Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., and Welling, M. (2018). Modeling Relational Data with Graph Convolutional Networks (R-GCN).
- Xu, D., Ruan, C., Korpeoglu, E., Kumar, S., and Achan, K. (2020). Inductive Representation Learning on Temporal Graphs (TGAT).
- Rossi, E., Chamberlain, B., Frasca, F., Eynard, D., Monti, F., and Bronstein, M. M. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs (TGN).
- Huang, X., Yang, Y., and others (2022). DGraph: A Large-Scale Financial Dataset for Graph Anomaly Detection.
- Elmougy, Y., and Liu, L. (2023). Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics (Elliptic++).
