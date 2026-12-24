# SentriFormer research progress

**ICRFCS-486 · 24 December 2026 · Phase 5C**

Five of eleven reviewer comments are resolved in the [revised manuscript](camera_ready_revision/phase_4/manuscript/main.pdf). Six remain open. The [reviewer responses](REVIEWER_RESPONSES.md#reviewer-compliance-dashboard) link each decision to its evidence.

## Completed corrections

| Comment | Change |
|---|---|
| R1.2 | Explained why the two dialogue evaluations use 31,912 and 28,907 pairs. |
| R1.3 | Documented the post-hoc category mapping and its macro F1. |
| R1.4 | Corrected Equation 3 and clarified calibration and sample selection. |
| R1.5 | Included all 33 routing categories, including rare classes. |
| R1.6 | Verified 24 references against the limit of 25. |

## Open work

| Comment | Evidence available | Next step |
|---|---|---|
| R1.1 Sentiment | 50 pilot decisions validated | Complete the [150-item blind study](http://localhost:8080/projects/6/data/) and repeat 100 judgments after 7–14 days. Report agreement and coverage separately from AI predictions. |
| R2.1 Optimization | Three-seed experiment schedule prepared | Validate the [Phase 6 returns](camera_ready_revision/phase_5c/README.md#phase-6-integration) and compare full training runs. |
| R2.2 Reply quality | [Blinded evaluation](camera_ready_revision/phase_5c/human_reply_evaluation/README.md) configured | Obtain SentriFormer Phase 6 and T5-small drafts, check privacy and collect expert ratings. |
| R2.3 Baselines | Matched frozen heads and a local Qwen comparison completed | Evaluate fine-tuned pretrained baselines. The Qwen routing sample covers only CFPB. |
| R2.4 Reproducibility | Three seeds per frozen head. Paired macro F1 intervals include zero. | Verify full training runs across seeds and document unresolved historical data exposure. |
| R2.5 CSAT imbalance | Inverse square-root weighting led all five [training folds](camera_ready_revision/phase_5c/results/cv.json) with mean macro F1 of 0.4475. | Check performance on independent data with enough two-star examples. |

## Data and evidence

The [rebuild](docs/reviewer_revision/verification.json) produced 3,533,185 records across 12 local Parquet files in `sentriformer/data/`. The original corpus had 5,526 more records. The historical splits remain unavailable.

See the [quality report](camera_ready_revision/phase_4/dataset_improvement_report.md), [reviewer figures](docs/reviewer_revision/figures/), and [Phase 5C results](camera_ready_revision/phase_5c/README.md). Full Phase 6 results and independent human evaluations are pending.
