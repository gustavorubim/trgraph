# Report Review: final_report_short.md

## Review against CS 7643 Deep Learning Final Report Rubric (60 pts)

---

## Overall Verdict

The report is well-written, technically sound, and avoids overclaiming. The numbers in the report match the actual experiment results. The structure covers most rubric items effectively. There are a few gaps that should be addressed before submission.

**Estimated score range: 49-54 / 60** (before fixes below)
**After fixes: 55-58 / 60**

---

## 1. Introduction / Background / Motivation

### 1.1 What did you try to do? (5 pts) — Score: 3.5/5

**What's good:**
- Section 1.1 clearly states the goal: "test whether targeted enhancements to graph neural networks can improve fraud detection on financial graphs."
- The ML question is well-framed: "which parts of a GNN actually matter most for performance?"

**Issue — Rubric says "absolutely no jargon":**
- The current intro immediately uses terms like "GNN", "message passing", "node representations", "graph convolution weights" without plain-language framing first.
- **Fix:** Add a 2-3 sentence plain-language opening before diving into technical terms. Something like: *"We tried to build a system that detects financial fraud by looking at the network of relationships between accounts and transactions — not just each account in isolation, but how it connects to others, what types of connections it has, and when those connections occurred. The core question: when fraud is extremely rare (1 in 100 accounts) and accounts are connected in complex webs, which aspects of the network matter most for catching fraudsters?"* Then transition into the technical framing.

### 1.2 How is it done today / limits of current practice? (5 pts) — Score: 4.5/5

**What's good:**
- Section 1.1 para 2-3 covers this well: rule-based systems, tabular classifiers, generic GNNs.
- Three specific limitations identified: temporal semantics, heterogeneous relations, class imbalance.
- Section 1.3 Related Work provides specific citations for current approaches.

**Minor gap:**
- Could briefly mention one or two specific real-world systems (even if anonymized) or industry practices to ground the "current practice" discussion. The jump from "rule-based systems" straight to GNNs skips the fact that most production systems use gradient-boosted trees on tabular features.

### 1.3 Who cares? If successful, what difference? (5 pts) — Score: 3.5/5

**What's good:**
- "$5 trillion annually" establishes economic scale.
- The finding that "graph construction matters more than loss tuning" is a genuinely useful practical insight.

**Gap:**
- This is underdeveloped. The rubric asks "what difference will it make?" — the report doesn't clearly articulate the practical consequence of the findings. Consider adding a sentence like: *"For practitioners building fraud detection systems, our results suggest that engineering the graph (adding reverse edges, choosing the right aggregation) is a more productive investment than tuning loss functions — a concrete design guideline for teams deploying GNNs on sparse financial networks."*

### 1.4 Data details (5 pts) — Score: 4.5/5

**What's good:**
- Table 1 is excellent — clear, concise, covers key properties.
- Section 2.1 provides good detail: fraud rates, feature counts, degree statistics, split strategies.
- Mentions anonymization, incomplete labels, feature missingness.
- References Datasheets for Datasets [10].

**Minor:**
- Could mention data collection process briefly (Elliptic = real Bitcoin blockchain data from Elliptic company; DGraphFin = anonymized financial social network from Finvolution Group). One sentence each would help.

---

## 2. Approach

### 2.1 What did you do exactly? (10 pts) — Score: 8.5/10

**What's good:**
- The capability ladder (Figure 1) is an excellent framing device — each model adds one capability.
- TR-GNN architecture is clearly described with the message-passing diagram (Figure 2).
- Training details (Section 2.3) are thorough: optimizer, loss, architecture dimensions, sampling, early stopping, seeds.
- The learned vs. non-learned parameter distinction is explicitly stated (Section 2.3 paragraph 2) — this directly addresses the rubric's DL-understanding questions.
- OAT protocol (Section 2.4, Figure 3) is well-documented with explicit decision gates.

**What's new is clearly stated:**
- "a simple temporal-relational message construction with a gated OAT workflow" — appropriately scoped.

**Minor gaps:**
- The report mentions code files (`run_baselines.py`, `run_trgnn.py`, etc.) but doesn't link to the GitHub repo in the approach section. The repo link only appears in the Appendix (line 315). Consider adding it earlier.
- Input/output representations could be slightly more explicit: *"Input: each node has a d-dimensional feature vector (182 for Elliptic TX, 17 for DGraphFin); edges carry integer relation type and time bucket IDs. Output: 2-class logits (normal, fraud) converted to probabilities via softmax."*

### 2.2 Problems anticipated / encountered (5 pts) — Score: 5/5

**What's good:**
- Section 4.3 directly addresses this with four specific problems: extreme class imbalance, focal loss failure, attention incompatibility, transductive evaluation blur.
- Section 3.3 opening paragraph shows iterative discovery: "The first things we tried were stronger baselines and local TR-GNN ablations... they did not solve DGraphFin, so we moved to a more systematic intervention study."
- Each problem has a concrete explanation of *why* it happened, supported by data.

---

## 3. Experiments and Results

### 3.1 Measurements, experiments, results (10 pts) — Score: 9/10

**What's good:**
- AP justified as primary metric (line 27): "directly measures ranking quality under class imbalance."
- Four experiment types: baselines (Table 2), ablations (Table 3), OAT study (Table 4), promoted validation (Table 5).
- Quantitative results with means, standard deviations, and relative improvements.
- Table 6 provides external comparison with appropriate caveats ("splits differ, not a direct comparison").
- Honest about mixed outcome: "the outcome is mixed but positive" (Section 5).
- The "why" behind results is well-argued in Section 4.1 (reverse edges, sum aggregation, focal loss failure, depth interaction).

**All numbers verified against actual result files:**
- Table 2 baseline AP values: all match raw data (MLP 0.2140, GraphSAGE 0.5017, TR-GNN 0.5255 on Elliptic TX, etc.)
- Table 3 ablation values: match result tables (sum_aggr 0.5364/0.0414, focal 0.5588/0.0361, etc.)
- Table 4 OAT values: match decisions.json and cumulative_path.csv
- Table 5 promoted results: match promoted result tables (0.0561, 0.0440, etc.)
- Table 5 relative improvements: all arithmetic verified (43.8%, 50.2%, etc.)

**One very minor numerical issue:**
- Table 2: TR-GNN DGraphFin Official AP reported as 0.0390. Actual mean of seeds (0.0393+0.0391+0.0384)/3 = 0.03893. This rounds to 0.0389, not 0.0390. The discrepancy is at the 4th decimal place — defensible but imprecise. Consider reporting 0.0389.

**Minor gap:**
- Code repository is mentioned but only in a brief reference in Section 2.3 and the Appendix. The rubric says "Make sure to mention any code repositories and/or resources that you used!" — consider making this slightly more prominent.

---

## 4. Additional Points

### 4.1 Figures / Tables / Visualizations (5 pts) — Score: 3/5

**What's good:**
- 6 tables, all well-formatted and informative.
- Mermaid diagrams (Figures 1-3) effectively illustrate the model ladder, TR-GNN block, and OAT protocol.
- Figure 4 (before/after AP bar chart) shows the key result visually.

**Issues:**
- **Mermaid rendering in PDF:** If this is submitted as a PDF, mermaid code blocks will likely render as raw text, not diagrams. You need to either (a) pre-render the mermaid diagrams to PNG/SVG and embed them as images, or (b) confirm your PDF pipeline supports mermaid. This could lose you points on the figures criterion.
- **Only one empirical figure included.** The repo has training curves, ROC/PR curves, confusion matrices, t-SNE embeddings, ablation heatmaps, OAT screen/confirm bar charts — these exist in `docs/figures/` and `results/*/figures/`. Including 2-3 more would significantly strengthen the paper. Suggested additions:
  - A ROC/PR curve comparison (e.g., DGraphFin promoted) to show the ranking improvement visually.
  - A training curve showing validation AP over epochs (demonstrates early stopping behavior and convergence).
  - The OAT cumulative path chart (`cumulative_incremental_ap.png`) to visually support Table 4.
  - A t-SNE embedding comparison (baseline vs promoted) to show qualitative separation.

### 4.2 Overall clarity (5 pts) — Score: 4.5/5

**What's good:**
- The report flows logically: motivation → data → models → experiments → discussion → conclusion.
- Self-contained — a DL peer could follow the entire argument.
- Technical details are sufficient for replication (dimensions, learning rates, seeds, etc.).
- Claims are consistently hedged: "in our experiments", "in this study", "supports X as a useful direction."

**Minor:**
- Section numbering jumps from "2. Approach" directly into subsections without much transition. Consider a one-sentence intro paragraph for Sections 2, 3, and 4.

### 4.3 Deep Learning understanding (5 pts) — Score: 4/5

**What's good (most rubric sub-questions addressed):**
- **Problem structure → model structure:** The capability ladder explicitly shows how model structure matches problem structure (flat → graph → relational → temporal).
- **Learned vs non-learned:** Section 2.3 explicitly enumerates these.
- **Loss function:** Weighted cross-entropy described; focal loss and alternatives tested in ablations.
- **Hyperparameters:** Listed (hidden_dim=128, dropout=0.3, etc.) and their effects shown in ablations (depth, fanout).
- **Optimizer:** Adam with lr=0.001, weight_decay=1e-4.
- **Framework:** PyTorch + PyTorch Geometric.
- **Early stopping:** patience=20 on validation AP.

**Gaps:**
- **Overfitting / generalization:** Not directly discussed. The report mentions early stopping but doesn't show or discuss whether models overfit (e.g., training AP vs validation AP gap). Adding one sentence like *"Early stopping triggered between epochs 40-80 across configurations, with training AP consistently above validation AP by 10-30%, suggesting moderate overfitting mitigated by dropout and early stopping"* would address this.
- **Input/output representations:** Implied but not stated as explicitly as the rubric wants. Consider one sentence: *"The neural network receives fixed-dimensional node feature vectors as input and outputs 2-class logits (normal, fraud); during training, softmax converts these to probabilities for cross-entropy loss computation, and during evaluation, the fraud-class probability is used for ranking (AP, AUROC) or thresholded for classification (F1)."*
- **Pre/post-processing:** Feature normalization (z-score on train split) is described in the code but not mentioned in the report. The F1-threshold tuning on validation is described only briefly. Add a sentence about feature preprocessing.

---

## 5. Team Contributions

### CRITICAL: Missing Required Table — Score: 0/? (not scored but required)

The rubric explicitly states: *"Your report must include a table with a row entry for each team member that provides a summary of what that member contributed to the project. All team members should contribute to the technical portion."*

The current report (line 318) only says: *"Both students contributed equally to this project."*

**Fix (required):** Add a table like:

```
| Team Member | Contributions |
|---|---|
| Gustavo Rubim | Implemented TR-GNN model and training pipeline, designed and ran OAT optimization study, DGraphFin data loader and temporal splits, ablation experiments, report writing |
| Michael Keading | Implemented baseline models (MLP, GraphSAGE, R-GCN), Elliptic++ data loader, evaluation metrics and visualization pipeline, result analysis, report writing |
```

(Adjust to reflect actual contributions.)

---

## 6. Reference Verification

All 12 references checked:

| Ref | Authors | Year | Venue | Status |
|---|---|---|---|---|
| [1] Weber et al. | 2019 | KDD Workshop | Correct |
| [2] Bellei et al. | 2024 | NeurIPS D&B | Correct (paper titled "Elliptic2", dataset also known as Elliptic++) |
| [3] Huang et al. | 2022 | NeurIPS D&B | Correct |
| [4] Schlichtkrull et al. | 2018 | ESWC | Correct |
| [5] Hamilton et al. | 2017 | NeurIPS | Correct |
| [6] Kipf & Welling | 2017 | ICLR | Correct |
| [7] Rossi et al. | 2020 | ICML Workshop | Correct |
| [8] Xu et al. | 2020 | ICLR | Correct |
| [9] Lin et al. | 2017 | ICCV | Correct |
| [10] Gebru et al. | 2021 | CACM | Correct |
| [11] Fey & Lenssen | 2019 | ICLR Workshop | Correct (PyTorch Geometric) |
| [12] Kingma & Ba | 2015 | ICLR | Correct |

**Note:** Reference [11] credits PyTorch Geometric but the original PyTorch framework (Paszke et al., 2019) is not separately cited despite being mentioned in Section 2.3 as "PyTorch [11]". The [11] citation actually points to PyG, not PyTorch itself. Either cite PyTorch separately or change the text to say "PyTorch Geometric [11]".

---

## 7. Overclaiming Check

The report is generally careful about claims. Specific examples of good hedging:

- "Our results **indicate** that graph-aware architectural decisions matter more..." (Abstract)
- "The splits and graph construction differ, so this is **not a direct comparison**" (Table 6 discussion)
- "the outcome is **mixed but positive**" (Conclusion)
- "we did **not** solve the dataset in an absolute sense" (Conclusion)
- "These temporal results should therefore be read as **split-aware transductive performance, not as a direct estimate of streaming deployment behavior**" (Section 4.3)

**One borderline claim:**
- Section 4.1: "Reverse edges let the model encode both 'sent to' and 'received from' patterns, which is **semantically meaningful** for fraud detection where **asymmetric interaction patterns are a key signal**." The claim about asymmetric patterns being "a key signal" is reasonable but not directly proven in the paper — it's inferred. Consider softening to "...which **may be** semantically meaningful for fraud detection where asymmetric interaction patterns **could be** a distinguishing signal."

---

## 8. Priority Fix List

### Must fix (before submission):

1. **Add team contributions table** with per-member technical contributions (rubric requirement).
2. **Render mermaid diagrams to images** or verify your PDF pipeline renders them. If submitting as markdown-to-PDF, test the output.
3. **Add a jargon-free opening** (2-3 sentences) to Section 1.1 before the technical framing.

### Should fix (for maximum points):

4. **Add 2-3 more empirical figures** from your existing `docs/figures/` directory. Best candidates:
   - ROC/PR curves for DGraphFin (baseline vs promoted)
   - Training curves showing convergence
   - OAT cumulative path visualization
5. **Add one sentence on overfitting/generalization** (training vs validation AP gap, early stopping behavior).
6. **Add one sentence on feature preprocessing** (z-score normalization on train split, missing value handling on DGraphFin).
7. **Fix reference [11]** — either cite PyTorch separately or change "PyTorch [11]" to "PyTorch Geometric [11]".
8. **Strengthen "who cares" section** with a practical takeaway sentence.

### Nice to fix (minor polish):

9. Table 2: TR-GNN DGraphFin Official AP — consider 0.0389 instead of 0.0390 (more precise).
10. Add brief data provenance (one sentence each for Elliptic++ and DGraphFin sources).
11. Soften the "asymmetric interaction patterns are a key signal" claim in Section 4.1.

---

## 9. Rubric Scorecard Summary

| Criterion | Max | Current Est. | After Fixes | Notes |
|---|---:|---:|---:|---|
| Problem statement (no jargon) | 5 | 3.5 | 4.5 | Add plain-language opening |
| Current practice / limits | 5 | 4.5 | 4.5 | Minor gap only |
| Who cares / impact | 5 | 3.5 | 4.5 | Add practical takeaway |
| Data details | 5 | 4.5 | 5.0 | Add provenance sentence |
| Approach (what/how/why/new) | 10 | 8.5 | 9.0 | Add input/output sentence |
| Problems encountered | 5 | 5.0 | 5.0 | Well covered |
| Experiments & results | 10 | 9.0 | 9.5 | Numbers verified, add repo link |
| Figures / tables | 5 | 3.0 | 4.5 | Add 2-3 figures, fix mermaid |
| Overall clarity | 5 | 4.5 | 4.5 | Already strong |
| DL understanding | 5 | 4.0 | 4.5 | Add overfitting + preprocessing |
| **Total** | **60** | **50.0** | **55.5** | |

Note: Team contributions table is required but not scored within the 60 points — however, omitting it could result in a deduction or flag.
