# CS7643 Rubric Check

Primary grading artifact assessed: `docs/final_report.md`.

Secondary note: `docs/final_report_short.md` works as a summary, but by itself it is too compressed to carry the full rubric, especially for data details, deep-learning implementation detail, and reproducibility.

Estimated score as written: **50/60**

Practical read:
- The report is strong on method, experiments, tables/figures, and evidence traceability.
- The biggest point risks are in the introduction rubric items: plain-language framing, explicit stakeholder impact, and a few missing "deep learning implementation" sentences in the full report.
- With 3-5 targeted text additions, this can plausibly move into the **54-56/60** range.

## Score Table

| Rubric item | Points | Est. | Where it is covered | Gap / risk |
|---|---:|---:|---|---|
| What did you try to do? No jargon. | 5 | 3.5 | `docs/final_report.md:18-31` states the goal, objectives, and success criteria. | The content is there, but it still uses class terms like "class imbalance," "temporal drift," "AP," and "multi-seed validation." A grader could say the objective is not stated in plain enough language. |
| How is it done today, and what are the limits of current practice? | 5 | 4.0 | `docs/final_report.md:140-148` covers prior graph methods and their limits; `docs/final_report.md:642-654` compares your setting to published DGraphFin results. | The full report is stronger on academic baselines than on the practical status quo. A short sentence about rule systems and feature-only models in the full report would make this cleaner. |
| Who cares? If successful, what difference will it make? | 5 | 3.0 | `docs/final_report.md:670-672` explains why errors matter in deployment. | This is the weakest introduction item. The full report does not clearly say, near the start, who benefits: AML teams, platforms, analysts, or why fewer false positives / better ranking matters operationally. |
| What data did you use? Include important datasheet-style details. | 5 | 4.0 | `docs/final_report.md:37-125` is strong on size, labels, sparsity, topology, split strategy, and class balance. `docs/final_report.md:672` notes anonymization and label-bias limits. | Good overall, but provenance / label process / missingness could be stated more explicitly in Section 2 instead of being scattered later. |
| What did you do exactly? Why did you think it would work? Anything new? | 10 | 9.0 | `docs/final_report.md:152-256` clearly describes the capability ladder, TR-GNN block, training pipeline, and ablation program. `docs/final_report.md:421-504` explains the OAT study. | Very solid. The only missing piece is one explicit sentence saying what is new: "simple temporal-relational message construction plus gated OAT optimization." |
| What problems did you anticipate / encounter? Did the first thing you tried work? | 5 | 4.5 | `docs/final_report.md:262-263` sets up the failed baseline phase; `docs/final_report.md:406-417` and `docs/final_report.md:634-662` explain what failed and why. | Strong. You could gain the last half-point by making the "first thing we tried did not work" statement explicit in one sentence. |
| How did you measure success? What experiments were used? What were the results? Did you succeed or fail, with evidence? Mention code/resources. | 10 | 9.0 | Metrics and protocol: `docs/final_report.md:127-138`. Baselines: `docs/final_report.md:264-335`. Ablations: `docs/final_report.md:337-419`. OAT: `docs/final_report.md:421-504`. External validation: `docs/final_report.md:506-620`. Repro artifacts: `docs/final_report.md:707-709`. | Strongest section. Minor gap: the full report does not include the GitHub repo URL, and it does not mention significance testing beyond multi-seed stability checks. |
| Appropriate use of figures / tables / visualizations | 5 | 5.0 | `docs/final_report.md:63-106`, `docs/final_report.md:320-326`, `docs/final_report.md:402-404`, `docs/final_report.md:477-502`, `docs/final_report.md:564-568`, plus Appendix B. | This is a clear strength. The report uses figures to support both data understanding and model results. |
| Overall clarity / self-contained manuscript | 5 | 4.0 | The document is self-contained and well structured across Sections 1-6. | The main clarity cost is density. The introduction is more technical than the rubric wants, and some long explanation paragraphs could be more direct. |
| Understanding of how the project relates to Deep Learning | 5 | 4.0 | Model structure and learned message passing: `docs/final_report.md:154-203`. Training/evaluation pipeline: `docs/final_report.md:205-256`. Hyperparameters, loss, sampling, early stopping: `docs/final_report.md:127-138`. Architecture-specific reasoning: `docs/final_report.md:626-638`. | Good, but not perfect. The full report should more explicitly say: what parameters are learned vs not learned, what framework was used, what the input/output representation is, and what parts are post-processing rather than learned. |

**Total estimated score: 50/60**

## What Is Already Strong

- The report has a real experimental story rather than a flat "we tried model X" writeup.
- The dataset section is much stronger than average because it includes structure diagnostics, not just counts.
- The results section is evidence-heavy: multiple seeds, multiple metrics, ablations, intervention study, and external validation.
- The report now avoids the biggest overclaim risks around causal language and temporal generalization.

## Highest-Leverage Gaps

These are the shortest edits with the highest expected point return.

1. Add a 4-6 sentence plain-English opening paragraph to Section 1.
   - Goal: answer "what did you try to do?" and "who cares?" with almost no jargon.
   - Missing today: `docs/final_report.md:18-31` is correct, but still too technical for that rubric bullet.

2. Add a short stakeholder / impact paragraph near the start of Section 1.
   - Say who benefits: compliance analysts, exchanges, platforms, investigators.
   - Say what improvement matters: better ranking of suspicious cases and fewer wasted reviews.

3. Add one compact "datasheet-style" paragraph in Section 2.
   - Include: where the datasets come from, what the labels mean, the fact that many nodes are unlabeled, and that DGraphFin has heavy feature missingness.
   - This would tighten the data rubric item even though much of the information already exists elsewhere.

4. Add one compact "deep learning implementation detail" paragraph in Section 3 or 2.3.
   - Include:
   - Framework: PyTorch + PyTorch Geometric.
   - Learned parts: relation embeddings, time embeddings, message MLP, update MLP, classifier.
   - Non-learned parts: threshold tuning, split masks, metrics, OAT gate rules.
   - Input / output: node features + graph edges in, fraud probability / logits out.
   - Loss / optimizer: weighted cross-entropy, Adam.

5. Add the repository URL in the full report's reproducibility section.
   - Right now the short report includes the GitHub link at `docs/final_report_short.md:299`, but the full report does not.

## Suggested Patch List

If you want the fastest path to a higher rubric score, add these exact items to `docs/final_report.md`:

- Section 1: a plain-English paragraph before the objective bullets.
- Section 1: one short paragraph on who cares and what difference success makes.
- Section 2.1 or 2.3: one paragraph on dataset provenance, label meaning, unlabeled nodes, and missing features.
- Section 3 or 2.3: one paragraph explicitly tying the project to deep learning implementation details.
- Section 6: add the GitHub repository URL and maybe one sentence naming the main scripts used for reproduction.

## If Graded On The Short Report Alone

Estimated score: **materially lower**, likely in the low-to-mid 40s out of 60.

Why:
- It covers the method and results reasonably well.
- It is weaker on datasheet-style data details.
- It is weaker on the "who cares?" requirement.
- It carries less deep-learning implementation detail than the full report.

## Bottom Line

As written, the **full report is in good shape for the class** and should score well on the technical parts of the rubric.

The remaining risk is not weak experimentation. It is mostly rubric alignment:
- make the introduction more human-readable,
- make the stakeholder impact explicit,
- make the deep-learning implementation details explicit in one place.

Those are small edits compared with the quality of the current experimental content.
