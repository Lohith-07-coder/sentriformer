# SentriFormer — Research Revision and Reviewer Responses

[Research information](#research-information) · [Architecture](#project-overview) · [Dashboard](#reviewer-compliance-dashboard) · [Reviewer 1](#reviewer-1) · [Reviewer 2](#reviewer-2) · [Progress](#research-revision-progress) · [Reproduction](#reproducibility-and-experimental-evidence) · [Tasks](#remaining-research-and-implementation-tasks)

## Research Information

**SentriFormer: A 12M-Parameter Multi-Task Transformer Trained from Scratch for Customer-Complaint Triage and Reply Drafting**

| Field | Record |
|---|---|
| Venue | ICRFCS-2027, 4–6 February 2027, paper ICRFCS-486 |
| Revision | 11 comments, Phase 3 core reconstruction complete, Phase 4 pending |
| Last updated | 22 December 2026 |
| Objective | Route a complaint, estimate sentiment and satisfaction, and draft an agent response on modest hardware. |
| Contribution | A shared model trained from scratch, a study of task interference and a closed-form repair for classification drift. |
| Parameters | 11,447,296 core and 11,654,698 unique with deployed heads |
| [Original corpus](sentriformer/data/corpus_stats.json) | 3,538,711 records |
| [Reconstructed corpus](docs/reviewer_revision/verification.json) | 3,533,185 records, 5,526 fewer |

The authors supplied the venue, dates and reviewer scope, also recorded in the December 21 audit. The acceptance letter was unavailable for independent inspection. This public record summarizes concerns without reproducing correspondence. The [paper](research_publications/SentriFormer_Paper/paper.pdf) and [LaTeX](research_publications/SentriFormer_Paper/main.tex) remain unchanged. The audit baseline is repository commit `6fcabce`. No submission tag was established, so the change inventory below covers the observable revision work.

**Evidence boundary.** Historical scores below come from saved experiment outputs. The December rebuild measures data preparation and engineering checks only. No model was scored on the rebuilt test set. All responses are drafts until manuscript integration and verification.

## Project Overview

A [byte-level BPE tokenizer](sentriformer/tokenizer/sentritokenizer_v1/) converts text into subword IDs. The [shared encoder](sentriformer/model/sentriformer.py) contextualizes each token. A masked mean excludes padding before the heads predict the support queue, sentiment and a satisfaction rating. The causal decoder attends to encoder states and earlier output tokens. The [pipeline](sentriformer/wsp/inference.py) can add conversation history for replies while keeping classification message-only. [SentriMail](apps/sentrimail/app/main.py) presents the draft for human review.

```mermaid
flowchart LR
    M[Complaint] --> B[Byte BPE]
    H[History for drafting] --> B
    B --> E[Shared encoder]
    E --> P[Masked mean]
    P --> R[33 routing labels]
    P --> S[3 sentiments]
    P --> C[5 CSAT ratings]
    E --> D[Causal decoder with cross-attention]
    D --> L[Tied vocabulary projection]
    L --> A[SentriMail draft review]
```

*Figure 1. Supported tasks. The experimental urgency head is excluded from the supported outputs.*

| Component | Verified specification |
|---|---|
| [Backbone configuration](sentriformer/checkpoints/config.json) | 4 encoder and 4 decoder layers, width 256, 8 attention heads, FFN 1,024, GELU, dropout 0.1 |
| Vocabulary and context | 16,000 entries, tied input and output embeddings, 512 maximum positions, 256-token dialogue context |
| [Routing labels](sentriformer/data/supervised/classification_labels.json) | 33 in the trained model. The generic configuration defaults to 21. |
| Original implementation | Span-corruption pretraining from scratch, supervised heads and reply fine-tuning, then joint optimization. [Training record](sentriformer/wsp_runs/WSP_FINAL_REPORT.md) |
| Deployed implementation | T5a step 2,000. [Validation replication](sentriformer/wsp_runs/t5/t5a_retest.json) on 500 contexts, sampling state 113, recorded broken-link rates of 5.8% for T4d and 0.4% for T5a. |
| Completed revision | Portable audit imports, recovery and agreement utilities, rebuilt core data, local checks and evidence tables. |
| Proposed | Controlled training comparisons, independent human ratings and camera-ready edits. |

```mermaid
flowchart LR
    M[M10.3 reply tuning] --> E[E1 head repair]
    E --> T[T3 joint training]
    T --> A[T4a role verification]
    A --> D[T4d portal filtering]
    D --> F[T5a deployed]
    D --> X[Historical sealed test]
    F --> V[Validation replication]
```

*Figure 2. Checkpoint lineage from [T3](sentriformer/wsp_runs/train/T3/config.json), [T4a](sentriformer/wsp_runs/train/T4a/config.json), [T4d](sentriformer/wsp_runs/train/T4d/config.json) and [T5a](sentriformer/wsp_runs/train/T5a/config.json). Only the deployed weights are present in the inventory.*

## Reviewer Compliance Dashboard

**11 total · 0 completed · 5 partially completed · 3 investigations completed · 2 pending implementation · 1 blocked.** All 11 remain open. 🟢 Completed requires the scientific evidence and manuscript change. 🟡 Partially completed indicates a concrete deliverable. 🔵 Investigation completed records a diagnosis only. 🔴 Pending implementation means the requested comparison has yet to run. ⚪ Blocked by missing dependencies identifies a specific unavailable input.

```mermaid
flowchart LR
    A[Summarize concern] --> B[Trace code and outputs]
    B --> C{Evidence sufficient?}
    C -->|No| D[Recover inputs or design study]
    D --> E[Collect and verify evidence]
    C -->|Yes| F[Draft correction]
    E --> F
    F --> G[Revise manuscript and cross-check]
    G --> H[Close comment]
```

*Figure 3. A working script or an explanation alone cannot close a comment.*

| ID | Reviewer Request | Original Problem | Work Completed | Evidence | Remaining Work | Status |
|---|---|---|---|---|---|---|
| [R1.1](#r11) | Validate complaint labels independently | The binary teacher cannot assign neutral | Separated provenance and prepared an audit form | [Source](sentriformer/wsp_runs/data/aux_data_report.json) | Obtain independent labels | 🟡 Partially completed |
| [R1.2](#r12) | Reconcile 31,912 and 28,907 pairs | Two populations share a dialogue label | Reconciled authorship exclusions | [Source](sentriformer/wsp_runs/t4/data/build_report.json) | Correct table notes | 🟡 Partially completed |
| [R1.3](#r13) | Explain the merged taxonomy | Post-hoc grouping was unclear | Published the complete mapping below | [Source](research_publications/_scripts/test_stats.py) | Disclose timing in paper | 🟡 Partially completed |
| [R1.4](#r14) | Specify fitting and selection | Matrix orientation and sample sizes were unclear | Derived the stored-weight update | [Source](sentriformer/wsp_runs/e1/fit_report.json) | Correct Equation 3 | 🟡 Partially completed |
| [R1.5](#r15) | Expose all 33 categories | The figure omits rare classes | Tabulated all saved class metrics | [Source](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) | Include appendix in paper | 🟡 Partially completed |
| [R1.6](#r16) | Limit the bibliography to 25 | 40 distinct cited works | Counted citations and reviewed pruning plan | [Source](research_publications/SentriFormer_Paper/references.bib) | Prune and compile | 🔵 Investigation completed |
| [R2.1](#r21) | Compare methods for reducing interference | Only fixed task weighting was evaluated | Traced historical stage losses | [Source](sentriformer/wsp/train_v2.py) | Run matched alternatives | 🔴 Pending implementation |
| [R2.2](#r22) | Obtain blinded expert ratings | Automatic proxies cannot establish usefulness | Prepared blinded forms and tested agreement code | [Source](sentriformer/wsp_runs/t5/t5a_retest.json) | Recruit and collect ratings | 🔵 Investigation completed |
| [R2.3](#r23) | Benchmark comparable pretrained systems | No matched predictive comparison | Separated latency evidence from quality claims | [Source](research_publications/_runs/latency_benchmark.json) | Fine-tune and compare baselines | 🔴 Pending implementation |
| [R2.4](#r24) | Quantify training variability | All recorded configurations use seed 0 | Audited configurations and missing checkpoints | [Source](sentriformer/wsp_runs/train/) | Recover initialization and repeat | ⚪ Blocked by missing dependencies |
| [R2.5](#r25) | Explain and mitigate two-star collapse | Two-star recall was zero | Checked counts and current weighting | [Source](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) | Test imbalance treatments | 🔵 Investigation completed |

**Shared historical setup.** Unless specified otherwise, model results below use [T4d test metrics](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) on the original September corpus. The [T4d run](sentriformer/wsp_runs/train/T4d/config.json) used seed 0, backbone/head learning rates of 0.00003/0.0003 and a 10,000-step budget. The [paper, §V](research_publications/SentriFormer_Paper/main.tex) reports an RTX 3060 Laptop GPU with 6 GB for original experiments. This differs from the revision machine. No figures below establish new model performance.

## Reviewer 1

<a id="r11"></a>

### R1.1 — Teacher-generated sentiment label validation

#### 1. Reviewer Request

Validate complaint labels independently. The binary teacher cannot assign neutral.

#### 2. Original Implementation

The [SST-2 teacher](legacy/model_training/distill.py) supplies positive or negative labels. [Auxiliary construction](sentriformer/wsp/build_aux_labels.py) adds three-way human GoEmotions labels.

#### 3. Problem Identified

Agreement with a teacher can inflate apparent generalization. Neutral labels identify the human source, and domain and annotation method vary together.

#### 4. Investigation Performed

Summed source counts in the auxiliary report and checked the origin-specific T4d confusion matrices.

#### 5. Changes Implemented

Separated provenance and prepared an audit form. **Pending work** — obtain independent labels.

#### 6. Technical Decisions and Justification

A blinded complaint sample stratified by source and predicted class can expose neutral omissions. Reddit labels alone cannot validate complaint labels.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [sentiment_audit_template.csv](camera_ready_revision/phase_2b/human_eval_templates/sentiment_audit_template.csv) | Separated provenance and prepared an audit form | Validate complaint labels independently |
| [aux_data_report.json](sentriformer/wsp_runs/data/aux_data_report.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical sentiment test, 20,453 rows including 3,012 human examples. Measure accuracy and negative recall.

#### 9. Results and Outputs

Teacher shares were 315,694/341,451 (92.46%) in training and 17,441/20,453 (85.27%) in testing. Accuracy was 88.1% overall, 92.30% on distilled labels and 63.7% on human labels. The displayed gap is 24.4 percentage points. Human negative recall was 17.14%. The distilled subset has zero neutral targets. Independent complaint audit: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Label evidence | Mixed accuracy | Origin-specific metrics and blank form | No new annotations |

#### 11. Manuscript Changes

§V, Tables III and VI and the sentiment confusion figure. Separate label sources and disclose the missing neutral class. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We have separated the two sources and documented the teacher’s coverage limitation. Independent complaint annotations are still needed to estimate teacher error.

#### 13. Remaining Work

- [ ] Sample and redact complaints, obtain two independent ratings and adjudicate disagreements.
- [ ] Obtain independent labels and verify the corresponding manuscript text.

#### 14. Verification Criteria

Publish sample counts, Cohen’s κ, confusion matrices and uncertainty by source, including neutral errors.

#### 15. Current Status

🟡 Partially completed

<a id="r12"></a>

### R1.2 — Dialogue evaluation sample discrepancy

#### 1. Reviewer Request

Reconcile 31,912 and 28,907 pairs. Two populations share a dialogue label.

#### 2. Original Implementation

[Full evaluation](sentriformer/wsp/eval_full.py) reads M10.4 pairs. [Multi-turn evaluation](sentriformer/wsp/eval_t4.py) uses the role-filtered population.

#### 3. Problem Identified

A customer message used as an agent target changes the task and the denominator. Comparing losses across formats can misattribute a data change to the model.

#### 4. Investigation Performed

Traced [role matching](sentriformer/wsp/build_t4_dialogue.py) and compared the saved [T3](sentriformer/wsp_runs/t4/eval/T3_test/metrics_numeric.json) and [T4d](sentriformer/wsp_runs/t4/eval/T4d_test/metrics_numeric.json) outputs.

#### 5. Changes Implemented

Reconciled authorship exclusions. **Pending work** — correct table notes.

#### 6. Technical Decisions and Justification

Retain both denominators and report input format. Filtering removes identified customer targets. The builder retains 27 unmatched cases, so role verification is incomplete for those rows.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Reconciled authorship exclusions | Reconcile 31,912 and 28,907 pairs |
| [build_report.json](sentriformer/wsp_runs/t4/data/build_report.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical dialogue test, T3 raw and T4d multi-turn formats, teacher-forced loss. The history subset contains 7,246 rows.

#### 9. Results and Outputs

1,747 self-replies plus 1,258 other customer targets account for 3,005 exclusions. T4d loss was 2.7690 on 31,912 pairs. On 28,907 retained rows T3/T4d losses were 2.5693/2.5003 and on history rows 2.8804/2.7462. The test files retain legacy field names such as `n_val`.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Population | 31,912 M10.4 | 28,907 role-filtered | 3,005 removed during original construction |

#### 11. Manuscript Changes

§V Table III and §VI Table VI. Footnote the broader evaluation and add the filtered results separately. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** The count difference reflects removal of identified customer-authored targets. We have reconciled the counts and will label each evaluation population explicitly.

#### 13. Remaining Work

- [ ] Add table footnotes and state the treatment of unmatched rows.
- [ ] Correct table notes and verify the corresponding manuscript text.

#### 14. Verification Criteria

Both table denominators must reconcile to the role report and corresponding evaluation files.

#### 15. Current Status

🟡 Partially completed

<a id="r13"></a>

### R1.3 — Original 33-class to merged 24-class routing

#### 1. Reviewer Request

Explain the merged taxonomy. Post-hoc grouping was unclear.

#### 2. Original Implementation

The model predicts 33 queues. A post-hoc function maps both target and prediction to product families before counting matches.

#### 3. Problem Identified

Within-family errors disappear. A higher grouped accuracy can coexist with poorer macro-F1 and cannot demonstrate improved original routing.

#### 4. Investigation Performed

Parsed the merge dictionary without executing the evaluation script and joined it to all original class names. Checked [aggregate results](research_publications/_runs/test_stats.json).

#### 5. Changes Implemented

Published the complete mapping below. **Pending work** — disclose timing in paper.

#### 6. Technical Decisions and Justification

Report the operational taxonomy first and the exploratory grouping second. Five merged families and 19 unchanged names yield 24 labels.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Published the complete mapping below | Explain the merged taxonomy |
| [test_stats.py](research_publications/_scripts/test_stats.py) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical T4d routing test, 123,229 rows at 512 tokens. Same predictions, two label spaces.

#### 9. Results and Outputs

Accuracy changes from 73.7% to 85.0% while macro-F1 changes from 0.3686 to 0.3640. See the [complete mapping and metrics](#routing-evidence).

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Label space | 33 classes | 24 families | Post-hoc scoring only |

#### 11. Manuscript Changes

§VI RQ1 and Table V. Mark the grouping exploratory and link the mapping with both macro-F1 values. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We confirm that this secondary analysis was post-hoc. The original 33-class metric remains the primary result.

#### 13. Remaining Work

- [ ] Insert the mapping reference and both measures in the manuscript.
- [ ] Disclose timing in paper and verify the corresponding manuscript text.

#### 14. Verification Criteria

Check all 33 inputs and 24 distinct outputs against the script and retain the original test denominator.

#### 15. Current Status

🟡 Partially completed

<a id="r14"></a>

### R1.4 — Closed-form ridge alignment construction

#### 1. Reviewer Request

Specify fitting and selection. Matrix orientation and sample sizes were unclear.

#### 2. Original Implementation

After reply tuning, pooled M10.3 features drifted from the joint model’s feature space. [E1](sentriformer/wsp/e1_realign.py) fits a linear map and folds it into each affected first dense layer.

#### 3. Problem Identified

The paper writes left multiplication. With PyTorch row batches the stored weight multiplies the transposed fitted map on the right. Reversing the order can change logits even for square matrices.

#### 4. Investigation Performed

Compared the implementation, fit report, [selection rules](sentriformer/wsp_runs/SELECTION_CRITERIA.md) and [finalization](sentriformer/wsp/e1_final.py).

#### 5. Changes Implemented

Derived the stored-weight update. **Pending work** — correct equation 3.

#### 6. Technical Decisions and Justification

A folded map changes no decoder weights and requires no extra inference layer. Validation selected an unpenalized fit from the ridge family.

For paired row features $X$ (new) and $Y$ (old), set $G=X^\top X$. The row-space solution is

$$
B=(G+\lambda\,\mathrm{tr}(G)I/256)^{-1}X^\top Y,\qquad A=B^\top.
$$

The code uses a linear solve. Because $XA^\top$ approximates $Y$, the first layer satisfies

$$
(XA^\top)W^\top=X(WA)^\top,\qquad W_{\mathrm{new}}=WA.
$$

The manuscript’s $AW$ reverses the stored-weight order.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Derived the stored-weight update | Specify fitting and selection |
| [fit_report.json](sentriformer/wsp_runs/e1/fit_report.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Seed 0, 200,000 classification training rows at 512 tokens and 15,217 CSAT training rows at 128. Select by validation accuracy, reserving test for final scoring.

#### 9. Results and Outputs

The sweep used 0, 0.0001, 0.001, 0.01 and 0.1. Selected λ = 0.0 means ordinary least squares. CSAT selected its own training features over routing or pooled features. Maximum orientation-check logit discrepancy was 7.63 × 10⁻⁶.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Stored weight | Paper uses A W | Code uses W A | Notation correction only |

#### 11. Manuscript Changes

§IV-C, Equation (3) and following sentence. Specify transpose, scaling, calibration populations and selection. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We have reconstructed the fitting and selection procedure and identified the orientation mismatch in the manuscript. The recorded model already uses right multiplication.

#### 13. Remaining Work

- [ ] Replace the equation and verify notation against the stored layer dimensions.
- [ ] Correct Equation 3 and verify the corresponding manuscript text.

#### 14. Verification Criteria

Equation, sample counts, selected source and orientation test must match E1.

#### 15. Current Status

🟡 Partially completed

<a id="r15"></a>

### R1.5 — Class-wise precision, recall and F1

#### 1. Reviewer Request

Expose all 33 categories. The figure omits rare classes.

#### 2. Original Implementation

The paper plots F1 only for categories with at least 500 test rows.

#### 3. Problem Identified

Weighted averages emphasize high-volume queues. A class can receive no correct predictions while global accuracy remains high.

#### 4. Investigation Performed

Read every `category_len512.per_class` entry and joined predicted counts by label. Compared the resulting list with the original label dictionary.

#### 5. Changes Implemented

Tabulated all saved class metrics. **Pending work** — include appendix in paper.

#### 6. Technical Decisions and Justification

Reporting support and predicted volume distinguishes rarely observed queues from never-selected queues. Preserve zero scores in the macro average.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Tabulated all saved class metrics | Expose all 33 categories |
| [metrics.json](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical T4d test, 33 labels, 512-token inputs, per-class precision, recall, F1 and counts.

#### 9. Results and Outputs

Twelve classes scored zero F1. Investigate the unpredicted App/website and Cancellation queues, sparse Refund Related and the legacy Virtual currency label. Low support makes individual estimates unstable. See the [full table](#routing-evidence).

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Coverage | Figure restricted to support ≥500 | 33 rows in tracker | Minority failures visible |

#### 11. Manuscript Changes

§VI RQ1, Figure 4 and proposed appendix. Retain the figure with an explicit link to the full table. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** The complete breakdown now includes all labels and prediction counts. We will add the table to the camera-ready material.

#### 13. Remaining Work

- [ ] Cross-check the appendix against saved metrics and discuss sparse queues.
- [ ] Include appendix in paper and verify the corresponding manuscript text.

#### 14. Verification Criteria

Support and predicted counts each sum to 123,229 and every original class appears exactly once.

#### 15. Current Status

🟡 Partially completed

### Routing evidence

Original T4d test metrics and exact secondary mapping. Identical names indicate no merge. Precision, recall and F1 are fractions rounded to four decimals. [Class metrics](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) · [Scoring code](research_publications/_scripts/test_stats.py)

| Original routing label | Post-hoc label | Precision | Recall | F1 | Support | Predicted |
|---|---|---:|---:|---:|---:|---:|
| App/website | App/website | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| Bank account or service | BANK_ACCOUNT | 0.6078 | 0.4883 | 0.5415 | 768 | 617 |
| Cancellation | Cancellation | 0.0000 | 0.0000 | 0.0000 | 24 | 0 |
| Checking or savings account | BANK_ACCOUNT | 0.7760 | 0.8310 | 0.8025 | 9,199 | 9,851 |
| Consumer Loan | Consumer Loan | 0.4612 | 0.3857 | 0.4201 | 477 | 399 |
| Credit card | CARD | 0.6473 | 0.5506 | 0.5950 | 5,756 | 4,896 |
| Credit card or prepaid card | CARD | 0.5663 | 0.6601 | 0.6096 | 5,151 | 6,004 |
| Credit reporting | CREDIT_REPORTING | 0.3762 | 0.5333 | 0.4412 | 1,530 | 2,169 |
| Credit reporting or other personal consumer reports | CREDIT_REPORTING | 0.8099 | 0.7470 | 0.7772 | 33,547 | 30,944 |
| Credit reporting, credit repair services, or other personal consumer reports | CREDIT_REPORTING | 0.7017 | 0.6940 | 0.6978 | 26,627 | 26,333 |
| Debt collection | Debt collection | 0.7748 | 0.7882 | 0.7814 | 18,488 | 18,807 |
| Debt or credit management | Debt or credit management | 0.3288 | 0.1832 | 0.2353 | 262 | 146 |
| Feedback | Feedback | 0.0000 | 0.0000 | 0.0000 | 24 | 0 |
| Money transfer, virtual currency, or money service | MONEY_TRANSFER | 0.7814 | 0.7798 | 0.7806 | 4,841 | 4,831 |
| Money transfers | MONEY_TRANSFER | 0.4194 | 0.3662 | 0.3910 | 71 | 62 |
| Mortgage | Mortgage | 0.8970 | 0.9280 | 0.9122 | 7,320 | 7,573 |
| Offers & Cashback | Offers & Cashback | 0.0000 | 0.0000 | 0.0000 | 6 | 0 |
| Onboarding related | Onboarding related | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| Order Related | Order Related | 0.3586 | 0.3689 | 0.3636 | 244 | 251 |
| Other financial service | Other financial service | 0.0000 | 0.0000 | 0.0000 | 16 | 0 |
| Others | Others | 0.0000 | 0.0000 | 0.0000 | 2 | 0 |
| Payday loan | PAYDAY | 0.2745 | 0.2800 | 0.2772 | 100 | 102 |
| Payday loan, title loan, or personal loan | PAYDAY | 0.3882 | 0.4165 | 0.4018 | 838 | 899 |
| Payday loan, title loan, personal loan, or advance loan | PAYDAY | 0.4125 | 0.5243 | 0.4618 | 904 | 1,149 |
| Payments related | Payments related | 0.0000 | 0.0000 | 0.0000 | 22 | 0 |
| Prepaid card | CARD | 0.5125 | 0.5524 | 0.5317 | 592 | 638 |
| Product Queries | Product Queries | 0.0000 | 0.0000 | 0.0000 | 40 | 0 |
| Refund Related | Refund Related | 0.0000 | 0.0000 | 0.0000 | 39 | 0 |
| Returns | Returns | 0.5162 | 0.7749 | 0.6197 | 431 | 647 |
| Shopzilla Related | Shopzilla Related | 0.0000 | 0.0000 | 0.0000 | 36 | 1 |
| Student loan | Student loan | 0.8125 | 0.8775 | 0.8437 | 3,240 | 3,499 |
| Vehicle loan or lease | Vehicle loan or lease | 0.5998 | 0.7779 | 0.6774 | 2,630 | 3,411 |
| Virtual currency | MONEY_TRANSFER | 0.0000 | 0.0000 | 0.0000 | 2 | 0 |

<a id="r16"></a>

### R1.6 — Maximum 25 references

#### 1. Reviewer Request

Limit the bibliography to 25. 40 distinct cited works.

#### 2. Original Implementation

The manuscript uses BibTeX and cites 40 unique keys across the paper.

#### 3. Problem Identified

The cited set exceeds the cap by 15 before adding any new comparison papers. Removing unused bibliography entries alone cannot fix this.

#### 4. Investigation Performed

Counted distinct keys in LaTeX citation groups and entries in the bibliography. The audit proposed retaining 22 works and reserving three slots.

#### 5. Changes Implemented

Counted citations and reviewed pruning plan. **Pending work** — prune and compile.

#### 6. Technical Decisions and Justification

Preserve primary datasets, methods and evaluation sources. Remove duplicate background citations only after checking the surrounding claims.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Counted citations and reviewed pruning plan | Limit the bibliography to 25 |
| [references.bib](research_publications/SentriFormer_Paper/references.bib) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Source audit of the current manuscript and bibliography. Model, split, seed and GPU are inapplicable.

#### 9. Results and Outputs

40 cited keys and 44 bibliography entries. No citations removed. Final compiled count pending.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Cited works | 40 | 40 | 0 removed |

#### 11. Manuscript Changes

Related Work, inline citations and References. Rebuild the PDF after edits. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We have identified the excess and a pruning strategy. The current manuscript still exceeds the requested limit.

#### 13. Remaining Work

- [ ] Select retained citations, update prose and compile the bibliography.
- [ ] Prune and compile and verify the corresponding manuscript text.

#### 14. Verification Criteria

Count at most 25 rendered references and check for unresolved citations or unsupported claims.

#### 15. Current Status

🔵 Investigation completed

## Reviewer 2

<a id="r21"></a>

### R2.1 — Alternative multi-task learning strategies

#### 1. Reviewer Request

Compare methods for reducing interference. Only fixed task weighting was evaluated.

#### 2. Original Implementation

The [T3 configuration](sentriformer/wsp_runs/train/T3/config.json) sets routing and dialogue weights to 1, sentiment and CSAT to 0.3 and experimental urgency to 0.5.

#### 3. Problem Identified

A change of training stage also changes data and objectives. Historical stage comparisons cannot isolate the effect of gradient conflicts.

#### 4. Investigation Performed

Compared the [ablation table](research_publications/SentriFormer_Paper/tables/tab_test.tex), trainer and [T4d log](sentriformer/wsp_runs/train/T4d/train_log.txt).

#### 5. Changes Implemented

Traced historical stage losses. **Pending work** — run matched alternatives.

#### 6. Technical Decisions and Justification

Compare fixed weights with uncertainty weighting and PCGrad under matched initialization, examples and update budgets. A frozen-encoder control can isolate decoder-induced drift.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Traced historical stage losses | Compare methods for reducing interference |
| [train_v2.py](sentriformer/wsp/train_v2.py) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical routing test at 512 tokens, specialist through T4d. Proposed comparisons must fix splits and decoding and record all task scores.

#### 9. Results and Outputs

Specialist 79.15%, joint heads 73.99%, sequential reply tuning 39.59%, repair 63.74%, T3 72.42%, T4d 73.71%. Alternative strategies: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Matched strategies | Fixed weights | Design recorded | No new training |

#### 11. Manuscript Changes

§IV-B and §VI RQ2, Table VI. Add controlled comparisons and task trade-offs. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** The ablation demonstrates interference but cannot rank alternative optimizers. We propose a matched comparison before drawing that conclusion.

#### 13. Remaining Work

- [ ] Restore or train a common initialization and run the fixed and alternative objectives.
- [ ] Run matched alternatives and verify the corresponding manuscript text.

#### 14. Verification Criteria

Publish configurations, per-task metrics, seed variability and compute budgets for matched runs.

#### 15. Current Status

🔴 Pending implementation

<a id="r22"></a>

### R2.2 — Human expert evaluation of generated replies

#### 1. Reviewer Request

Obtain blinded expert ratings. Automatic proxies cannot establish usefulness.

#### 2. Original Implementation

The project measured reply properties with pattern checks and reference overlap. Prior automated ratings do not constitute independent expert judgments.

#### 3. Problem Identified

A fluent response can give incorrect instructions. Lower link or repetition rates do not establish factual correctness or customer satisfaction.

#### 4. Investigation Performed

Reviewed validation outputs, separated urgency annotations from reply assessment and exercised agreement calculations on synthetic ratings.

#### 5. Changes Implemented

Prepared blinded forms and tested agreement code. **Pending work** — recruit and collect ratings.

#### 6. Technical Decisions and Justification

Blind system identity, randomize response order and separate the key from ratings. Measure helpfulness, context, correctness and expected satisfaction on independent 1–5 scales.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [compute_inter_rater_agreement.py](camera_ready_revision/phase_2b/scripts/compute_inter_rater_agreement.py) | Prepared blinded forms and tested agreement code | Obtain blinded expert ratings |
| [t5a_retest.json](sentriformer/wsp_runs/t5/t5a_retest.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical 500-context validation replication, sampling state 113. Proposed expert study uses matched redacted contexts and multiple independent raters.

#### 9. Results and Outputs

Generic phrasing was 25.8% for T4d and 16.6% for T5a in the automated replication. Expert scores: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Human evidence | No verified reply ratings | Blank forms and tested scoring | No human results |

#### 11. Manuscript Changes

§VI RQ3 and Limitations. Add sampling, expertise, blinding, agreement and criterion scores. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We prepared a blinded evaluation protocol and tested the scoring utility on fixtures. Expert review remains outstanding.

#### 13. Remaining Work

- [ ] Recruit qualified raters, pilot the rubric, collect ratings and retain the key privately.
- [ ] Recruit and collect ratings and verify the corresponding manuscript text.

#### 14. Verification Criteria

Report coverage, disagreement, ordinal agreement, uncertainty and anonymized aggregate comparisons.

#### 15. Current Status

🔵 Investigation completed

<a id="r23"></a>

### R2.3 — Pretrained Transformers and established language models

#### 1. Reviewer Request

Benchmark comparable pretrained systems. No matched predictive comparison.

#### 2. Original Implementation

The paper reports an internal specialist, majority routing and development stages. The [baseline code](research_publications/_scripts/baselines.py) alone establishes no pretrained quality result.

#### 3. Problem Identified

Hardware timings and scores from other datasets do not control for taxonomy, task difficulty or preprocessing.

#### 4. Investigation Performed

Checked the latency output and manuscript tables for matched classification and generation results. Excluded unsupported legacy comparisons.

#### 5. Changes Implemented

Separated latency evidence from quality claims. **Pending work** — fine-tune and compare baselines.

#### 6. Technical Decisions and Justification

Use TF-IDF with logistic regression as a simple control, DistilBERT for classification and T5-small for drafting. Match examples and report cost alongside accuracy.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Separated latency evidence from quality claims | Benchmark comparable pretrained systems |
| [latency_benchmark.json](research_publications/_runs/latency_benchmark.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Proposed frozen revision splits with identical evaluation IDs. Record initialization, seeds, tuning budget, decoding, latency hardware and peak memory.

#### 9. Results and Outputs

Historical majority routing accuracy was 27.2% in Table VI. Matched pretrained scores: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| External comparisons | No matched results | Protocol defined | No measured gain |

#### 11. Manuscript Changes

Related Work, §V and §VI Table V. Add matched rows and separate latency from task quality. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We have identified the missing comparison and specified task-appropriate baselines. Their relative performance remains unknown.

#### 13. Remaining Work

- [ ] Freeze datasets, tune only on validation and archive baseline outputs.
- [ ] Fine-tune and compare baselines and verify the corresponding manuscript text.

#### 14. Verification Criteria

Verify identical examples, label maps and metrics plus comparable resource measurements.

#### 15. Current Status

🔴 Pending implementation

<a id="r24"></a>

### R2.4 — Multiple random seeds and reproducibility

#### 1. Reviewer Request

Quantify training variability. All recorded configurations use seed 0.

#### 2. Original Implementation

All 11 saved training configurations specify seed 0. The [bootstrap analysis](research_publications/_scripts/test_stats.py) resamples predictions from a trained model.

#### 3. Problem Identified

Sampling uncertainty conditional on one model does not estimate variability across initializations or data orders.

#### 4. Investigation Performed

Compared every saved training configuration and the [checkpoint inventory](docs/reviewer_revision/verification.json). The E1 initialization for T3 and original training splits are unavailable.

#### 5. Changes Implemented

Audited configurations and missing checkpoints. **Pending work** — recover initialization and repeat.

#### 6. Technical Decisions and Justification

For historical replication recover the same starting state. A new initialization on the December corpus defines a separate experiment. Proposed seeds 0, 42 and 123 vary fine-tuning while holding pretraining fixed.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [dataset_inventory.py](camera_ready_revision/phase_2/scripts/dataset_inventory.py) | Audited configurations and missing checkpoints | Quantify training variability |
| [train](sentriformer/wsp_runs/train/) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical T3 and T4d, seed 0. Planned repeats share validation selection rules and fixed examples. Report per-seed values and mean ± sample SD.

#### 9. Results and Outputs

11 configurations, one distinct seed. Across-seed variance: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Distinct seeds | 1 | 1 | Replication blocked |

#### 11. Manuscript Changes

§V optimization settings and §VI results. Identify which stages vary and report dispersion. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** The stored runs are single-seed. We cannot infer stability from the existing bootstrap intervals and need the missing initialization for comparable reruns.

#### 13. Remaining Work

- [ ] Recover and hash starting weights and splits or register a new reconstruction study.
- [ ] Recover initialization and repeat and verify the corresponding manuscript text.

#### 14. Verification Criteria

Archive at least three distinct seed runs per selected method, their scores and aggregate dispersion.

#### 15. Current Status

⚪ Blocked by missing dependencies

<a id="r25"></a>

### R2.5 — Two-star satisfaction prediction failure

#### 1. Reviewer Request

Explain and mitigate two-star collapse. Two-star recall was zero.

#### 2. Original Implementation

The five-way CSAT head uses [inverse square-root weighting](sentriformer/wsp/train_v2.py). The [training log](sentriformer/wsp_runs/train/T4d/train_log.txt) records 15,217 survey examples.

#### 3. Problem Identified

High overall accuracy obscures a rare rating with no true positives. Imbalance is plausible, but the confusion matrix alone does not establish causality.

#### 4. Investigation Performed

Compared the two-star row, prediction count and support against the loss implementation and neighboring ratings.

#### 5. Changes Implemented

Checked counts and current weighting. **Pending work** — test imbalance treatments.

#### 6. Technical Decisions and Justification

Compare existing weights, stronger reweighting and an ordinal loss. Monitor MAE and within-one accuracy so gains on a rare rating do not hide larger errors elsewhere.

#### 7. Files Modified or Created

| File | Modification | Purpose |
|---|---|---|
| [REVIEWER_RESPONSES.md](REVIEWER_RESPONSES.md) | Checked counts and current weighting | Explain and mitigate two-star collapse |
| [metrics.json](sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) | Reviewed, unchanged | Trace the original evidence |

#### 8. Experimental Setup

Historical T4d CSAT test, 870 ratings. Evaluate per-star precision, recall and F1 plus macro-F1, MAE and quadratic weighted κ.

#### 9. Results and Outputs

16 true two-star cases, one two-star prediction and zero correct. Precision, recall and F1 were all zero despite 72.41% overall accuracy. Mitigation: Pending experimental verification.

#### 10. Before vs After Comparison

| Metric or Feature | Original | Revised | Change |
|---|---|---|---|
| Two-star recall | 0/16 | No new estimate | Diagnosis only |

#### 11. Manuscript Changes

§VI RQ1, Figure 5 and Table VI. Add per-rating support, errors and ablations. **Not incorporated.**

#### 12. Response to Reviewer

**Draft.** We confirmed the two-star failure and documented the current weighting. We will test whether changing the loss improves minority recall without excessive ordinal error.

#### 13. Remaining Work

- [ ] Compare losses on validation and quantify uncertainty for rare ratings.
- [ ] Test imbalance treatments and verify the corresponding manuscript text.

#### 14. Verification Criteria

Require matched confusion matrices, per-star scores and uncertainty before claiming improvement.

#### 15. Current Status

🔵 Investigation completed

## Research Revision Progress

### Phase 1 — Repository and Research Audit

The 21 December audit covered the project, compliance matrix, missing artifacts, experiment plan, roadmap, manuscript corrections and compute requirements. The public findings appear above. The original working reports stay local because they contain machine paths, review material and outdated availability statements.

The [historical model card](sentriformer/wsp_runs/FINAL_T4d/MODEL_CARD.md) describes T4d as the default at that time. Current inference selects T5a. A second issue concerns the [validation table](research_publications/SentriFormer_Paper/tables/tab_val.tex). Its 74.22% control matches [T5a control](sentriformer/wsp_runs/eval_full/T5a_ctrl_val/metrics.json), whereas [T4d control](sentriformer/wsp_runs/eval_full/T4d_ctrl_val/metrics.json) gives 73.94%. Identify the intended parent and correct the row before submission.

### Phase 2 — Environment and Model Verification

The environment, recovery and checkpoint checklists were followed by model checks, a validation plan and a decision to prioritize label quality over increasing corpus size. The [December 22 verification record](docs/reviewer_revision/verification.json) supersedes the initial missing-file inventory for the core data.

| Check | Observed result |
|---|---|
| Runtime | Python 3.11.15, torch 2.6.0+cu124, CUDA 12.4, RTX 3050 Laptop 6 GB, CUDA matrix operation passed |
| [Architecture suite](sentriformer/model/test_architecture.py) | 5/5 groups passed, covering counts and weight tying, shapes, causal masking and cache, tokenizer integration, tiny synthetic overfit |
| T5a | SHA-256 matched, strict load passed, step 2,000, 11,654,698 unique parameters including heads |
| Tokenizer | 16,000 entries, encoder, decoder and output weights tied |
| Inference | Direct CLI passed. Single cold analysis took 738.74 ms on CPU and 685.79 ms on CUDA. These are diagnostics with startup effects, unsuitable for speed comparisons. |

### Phase 2B — Portability and Recovery Automation

[Dialogue audit](sentriformer/evaluation/audit_dialogue_responses.py) and [three-way audit](sentriformer/evaluation/audit_m10_3_threeway.py) now derive the root from their location or `SENTRIFORMER_ROOT`. Each creates its output folder in `main()`. Imports with both destinations set to an absent directory left it absent. The environment check no longer intercepts directory creation.

The [fixture suite](camera_ready_revision/phase_2b/scripts/test_phase2b_fixtures.py) passed 4/4 groups covering folder and ZIP recovery, download guards, miniature reconstruction and agreement calculations. The [blank templates](camera_ready_revision/phase_2b/human_eval_templates/) separate sentiment labels, blinded replies and the system key. Filled forms belong outside Git. Recovery of original artifacts remains preferable for historical replication. A versioned retraining study is the fallback.

### Phase 3 — Core Dataset Reconstruction

| Source | Input under `rawdata/` | Retained records |
|---|---|---:|
| [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) | `complaints.csv` | 2,442,978 |
| [Twitter Customer Support](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) | `twcs.csv` | 1,048,999 |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | `bitext.csv` | 24,272 |
| [E-commerce customer support](https://www.kaggle.com/datasets/akashbommidi/customer-support-data) | `archive (1)/Customer_support_data.csv` | 16,936 |

The live CFPB archive lacked the narrative column. The [pinned mirror](https://huggingface.co/datasets/vivekkopthsd/cfpb-consumer-complaints/tree/280afed1c919ffc14802e0771b895da323b86a48) describes 17,021,062 raw rows. The verified extracted CSV was 9,092,686,088 bytes. This differs from the [September manifest](docs/DATA_SOURCES.md). Historical scores cannot be transferred to this reconstruction.

```mermaid
flowchart TD
    S[Four local CSV inputs] --> C[Validate columns and clean text]
    C --> N[Filter unusable text and deduplicate]
    N --> G[Assign order, conversation or text group]
    G --> H[Deterministic group hash]
    H --> J[Train, validation and test JSONL]
    J --> A{Shared group IDs?}
    A -->|Yes| X[Stop export]
    A -->|No| P[Three canonical Parquet files]
    A -->|No| Q[Nine supervised Parquet files]
```

*Figure 4. Actual [core builder](sentriformer/corpus/build_corpus.py). The separate recovery utility was tested on fixtures.*

The [cleaner](sentriformer/corpus/cleaner.py) unescapes HTML, normalizes Unicode and whitespace and removes controls. Deduplication hashes normalized text or Twitter message–reply pairs. Deflections lose their response target. [Group hashing](sentriformer/corpus/splitter.py) assigns approximately 90/5/5. A group intersection check found zero train–validation, train–test and validation–test overlaps. This does not assess semantic duplicates or authorship quality.

The builder now checks the narrative header, uses repository-relative paths, supports [local Bitext](sentriformer/corpus/extract_bitext.py), streams [CFPB chunks](sentriformer/corpus/extract_cfpb.py), stabilizes nullable string columns and keeps local statistics separate. [Core checks](camera_ready_revision/phase_2/scripts/check_core.py) read all 12 files and verified counts, split fields, required nonempty values and CSAT bounds.

![December corpus split counts](docs/reviewer_revision/splits.png)

*Figure 5. Record counts from the [local build summary](docs/reviewer_revision/verification.json). The canonical splits contain 3,179,966 training, 176,323 validation and 176,896 test rows.*

| Directory and file family | Train | Validation | Test |
|---|---:|---:|---:|
| `sentriformer/data/{split}.parquet` | 3,179,966 | 176,323 | 176,896 |
| `supervised/classification_*` | 2,214,255 | 122,701 | 122,958 |
| `supervised/dialogue_*` | 893,795 | 49,550 | 49,866 |
| `supervised/csat_*` | 15,217 | 849 | 870 |

The supervised folders are under `sentriformer/data/`. These overlapping subsets exclude later sentiment, urgency and role-filtered multi-turn builds. The inventory found four core inputs, twelve processed files and only T5a among nine expected checkpoints.

## Reproducibility and Experimental Evidence

Use PowerShell at the repository root. The [requirements](camera_ready_revision/phase_2/requirements_phase2.txt) describe setup. The [recorded versions](docs/reviewer_revision/verification.json) describe the tested environment. Setup and acquisition are instructions for a fresh checkout. Verification reused the existing environment.

```powershell
uv venv --python 3.11 .venv-phase2
$py = ".venv-phase2/Scripts/python.exe"
$p = "camera_ready_revision/phase_2/scripts"
$b = "camera_ready_revision/phase_2b/scripts"
uv pip install --python $py torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python $py -r camera_ready_revision/phase_2/requirements_phase2.txt
$env:PYTHONUTF8 = "1"
& $py "$p/run_architecture_tests.py"
& $py "$p/verify_environment.py"
& $py -I sentriformer/wsp/inference.py "My card was charged twice."
& $py "$b/test_phase2b_fixtures.py"
& $py "$p/dataset_inventory.py" --no-hash --out rawdata/inventory.json
& $py "$p/check_core.py"
& $py -I sentriformer/wsp/eval_full.py --help
```

[Architecture wrapper](camera_ready_revision/phase_2/scripts/run_architecture_tests.py) resolves the legacy test root in memory. [Environment verification](camera_ready_revision/phase_2/scripts/verify_environment.py) loads the trusted deployed checkpoint and exercises inference. Keep its full output local. Inventory checks presence without hashing in this mode. Core checks require the December-style local build statistics.

Follow the [input and extraction guide](README.md#rebuild-the-training-corpus) before running `& $py -m sentriformer.corpus.build_corpus`. This replaces local splits. For recovery and alternate workspaces the following are interface examples. Replace private paths with trusted local inputs. No original backup or completed annotations are distributed.

```powershell
& $py "$b/download_original_datasets.py" --list
& $py "$b/recover_artifacts.py" --source private/backup.zip --dry-run --out-dir private/recovery
& $py "$b/rebuild_datasets.py" --version-tag pilot --out-dir reconstruction_workspace/pilot --custsupp-csv "rawdata/archive (1)/Customer_support_data.csv" --max-per-source 100 --skip-tokens
& $py "$b/compute_inter_rater_agreement.py" sentiment --rater-a private/a.csv --rater-b private/b.csv
& $py "$b/compute_inter_rater_agreement.py" replies --raters private/reply-a.csv private/reply-b.csv
```

The [downloader](camera_ready_revision/phase_2b/scripts/download_original_datasets.py) lists sources and guards rolling snapshots. [Recovery](camera_ready_revision/phase_2b/scripts/recover_artifacts.py) inspects a backup before copying. [Versioned reconstruction](camera_ready_revision/phase_2b/scripts/rebuild_datasets.py) produces separate outputs. Agreement uses Cohen’s κ for sentiment and ordinal statistics for blinded replies.

**Deferred commands.** [Dataset validation](camera_ready_revision/phase_2/scripts/validate_datasets.py) accepts `--tasks canonical,classification,csat --out private/validation.json`. [Scaling analysis](camera_ready_revision/phase_2/scripts/dataset_scaling_analysis.py) reads available distributions. Both belong to later analysis. The following validation-only example requires compatible historical classification, CSAT, sentiment, urgency and M10.4 dialogue splits. Only the CLI help was exercised. No sealed-test evaluation or research training ran.

```powershell
& $py -I sentriformer/wsp/eval_full.py --ckpt wsp_runs/FINAL_T5a/sentriformer_t5a.pt --name revision_check --split val
```

## Remaining Research and Implementation Tasks

```mermaid
flowchart TD
    A[Validate and freeze a version] --> B[Audit teacher labels]
    A --> C[Review CSAT imbalance]
    B --> D[Compare task sharing and pretrained baselines]
    C --> D
    D --> E[Repeat across seeds]
    E --> F[Blind expert evaluation]
    F --> G[Compute uncertainty and reconcile tables]
    G --> H[Verify camera-ready responses]
```

*Figure 6. Proposed work after Phase 3. No outcomes are implied.*

- [ ] **Dataset quality** — verify taxonomy coverage, cross-source duplicates, role validity and snapshot hashes.
- [ ] **Teacher validation** — adjudicate a stratified complaint audit and report neutral omissions.
- [ ] **Sentiment** — compare human-only and three-way supervision with the binary teacher.
- [ ] **CSAT** — test class weighting and ordinal objectives with rare-class intervals.
- [ ] **Alternative architectures** — compare sharing, gradient handling and frozen controls.
- [ ] **Pretrained comparisons** — match classification and generation examples and budgets.
- [ ] **Multi-seed training** — recover initialization or register a new experiment and publish run-level results.
- [ ] **Human evaluation** — blind replies and measure agreement before releasing aggregates.
- [ ] **Statistical analysis** — distinguish paired sampling intervals from training variance.
- [ ] **References** — reduce to at most 25 and verify the compiled bibliography.
- [ ] **Camera-ready manuscript** — update equations, class appendix, populations, control row and checkpoint attribution.
- [ ] **Final verification** — link each response to a manuscript location and reproducible evidence before closure.

### Revision history

| Date | Reviewer ID | Changes | Evidence | Status |
|---|---|---|---|---|
| 2026-12-21 | All | Initial audit, manuscript inconsistencies and recovery requirements | [Audit summary](#research-revision-progress) | Investigation |
| 2026-12-22 | R1.1–R1.5, R2.2, R2.4 | Verified model and fixtures, rebuilt and checked core files, documented label and evaluation boundaries | [Verification](docs/reviewer_revision/verification.json) | Engineering checks passed |
| 2026-12-22 | All | Published response drafts, class table and closure criteria | [Dashboard](#reviewer-compliance-dashboard) | 11 open |

For each subsequent run, add the date, dataset revision, checkpoint hash, seed, evaluation population and aggregate artifact before changing a status.
