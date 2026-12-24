# Phase 5B · SentriFormer validation diagnostics

[CSAT table](logit_adjustment/README.md) · [Ordinal heads](ordinal_regression/README.md) · [Conflict table](gradient_analysis/README.md) · [Phase 6](configurations/README.md) · [Highlighted manuscript](../phase_4/manuscript/main.pdf#page=6)

**Scope.** This is a local revision study of the deployed T5a checkpoint. Historical E1 and T4d weights and the original row-level training manifests are unavailable. Reconstructed validation records may have been seen by T5a. These scores are diagnostic and cannot support an independent generalization claim. The newly fitted heads use only filtered training rows. No sealed-test performance was consulted. A confirmatory run requires a documented initialization independent of the holdout, or demonstrably later unseen complaints with frozen scoring. Do not reuse these validation results as a sealed test.

## Model and cohorts

Strict loading verified every state tensor and [checkpoint digest](results/architecture.json). The [deployed lineage](../../sentriformer/wsp_runs/FINAL_T5a/MODEL_CARD.md) is T3 → T4a → T4d → T5a. The [original configuration](../../sentriformer/wsp_runs/train/T5a/config.json) uses seed 0, 10,000 steps and 33 categories from the taxonomy, overriding the base config's 21. There are 11,654,698 unique parameters. Both stacks have four layers, 256 hidden dimensions, eight 32-dimensional heads and 1,024 feed-forward dimensions. Token embeddings and the language model projection share storage. The 16,000-token vocabulary supports 512 positions. Masked mean pooling feeds the category, three-way sentiment plus urgency, and five-star heads.

The [CSAT cache](embeddings/core.py) verifies hashes against the cleared Phase 5A snapshot and checks the 600 reserved records. The 14,959 train and 831 validation examples include 273 and 17 two-star cases respectively. [Cohort construction](embeddings/cohorts.py) samples 30,000 routing train and 10,000 validation cases without replacement, seeds 486 and 123. It joins canonical groups, filters collisions in sequence and applies the holdout guard. Kept 29,778/9,913 routing and 3,862/774 single-turn reply examples. These are bounded subsets of the reconstructed data. Historical multi-turn data, urgency labels and original supervised sentiment rows are missing.

Disk-backed FP32 caches use evaluation and inference modes with dynamic padding and batches of 48 or 128. Checkpoints commit each 2,048 rows with private IDs, split, model, dataset and tokenizer fingerprints. The full matrices total 57,337,472 bytes. Direct checks on 32 positions per cache showed maximum error below 0.000001. [CSAT train](results/csat_train_cache.json) took 2.93 seconds versus 0.038 seconds for a warm read and device copy. [CSAT validation](results/csat_val_cache.json), [routing train](results/routing_train_cache.json), [routing validation](results/routing_val_cache.json) and the [training-only sentiment probe](results/sentiment_train_cache.json) report peak allocation and throughput. Reduced precision is used in GPU training where supported. Cached validation features use FP32 to avoid rounding drift.

## R2.5 · two-star collapse

The deployed head scored .3305 macro F1 and zero two-star recall. The [selection rule](configurations/selection.json) ranks mean macro F1 across seeds 0, 42 and 123, then lower MAE and higher accuracy. Trainable heads use AdamW, 15 epochs, batch 256, learning rate .01 and matched within-seed permutations. E3 uses inverse square roots of training counts, E4 effective-number weights with beta .999, E5 focal gamma 2. E2 reuses unweighted E1 logits. [Run-level results](results/csat.json) contain five-class precision, recall, F1, confusion matrices, time, memory, parameter counts and errors. E0 has no trained parameters and its timing is evaluation only.

| Frozen setting | Previous MiniLM macro F1 | T5a macro F1 | T5a two-star F1 |
|---|---:|---:|---:|
| CE | .2988 | .2987 | .0000 |
| Adjustment .50 | .3373 | .3448 | .0749 |
| Inverse square root | .3343 | .3513 | .0766 |
| Focal | .3181 | .3028 | .0000 |
| CORAL | .3304 | .3525 | .1006 |

[MiniLM](../phase_5a/csat_results.json) had one seed and different features. T5a may have historical exposure. This comparison is descriptive. The new sweep peaked at .3555 ± .0064 seed SD with tau .80. Accuracy dropped from .7112 for CE to .6201. The adjusted classifier detected 2, 5 and 2 of 17 two-star cases. Its mean precision was .0558. The [paired bootstrap](results/statistics.json) resampled the same rows within each rating across methods and seeds 2,000 times. The 95% macro-F1 difference interval was [.0303, .0858] versus CE and [−.0031, .0553] versus the deployed head. Neither corrects for model selection. Repeated seeds are not independent additional complaints. Even 3 successes out of 17 would have an exact interval of roughly 3.8%–43.4%. No deployment change is supported.

[Conflict analysis](csat_experiments/quality.json) found 258 discarded normalized keys. Their retained candidate ratings from one to five numbered 35, 10, 14, 41 and 158. Across all raw variants, 36 groups included two-star scores, 208 contained literal identical text with distinct scores, 217 spanned categories and 119 had a retained training neighbor at normalized character similarity of at least 92%. The 8,153 raw rows for these keys all had survey and response on the same calendar date. The survey lacks time of day and a resolution timestamp. The data cannot establish order relative to resolution. The model receives remarks without the service trajectory or outcome. Observed conflicts show lost predictive information but do not identify a causal mechanism.

## R2.1 · local gradient alignment

[24 matched draws](results/gradients.json) use unscaled task losses in evaluation mode on real training inputs. Shared gradients include the token matrix tied to the decoder and four encoder layers. Routing versus generation had 14 negative cosines, mean −.00221. CSAT versus generation had 12, mean −.00173. Local opposition does not establish a drop in task quality. [Sentiment](results/teacher_probe.json) uses a separate, strictly diagnostic binary SST-2 teacher on 512 training inputs (505 negative and seven positive). There are no neutral targets, human truth or accepted silver labels in this probe. Interpret the four-task analysis cautiously. These derived targets are excluded from all optimizer runs and the laptop archive.

[Seven smoke runs](results/smoke.json) each used six updates, two accumulated microbatches, task sizes 8/4/4 for routing, CSAT and reply, CSAT every third joint update, BF16 where available and gradient clipping at one. M0 uses original available-task weights 1/.3/1. M1 learns log scales. M2 projects conflicting shared gradients and leaves task-only heads alone. M3 blocks reply gradients into the encoder including the tied embedding. M4 isolates each real task in a separate model. Missing tasks have no loss. Start with M0 versus M2, then compare M3 and specialists. No quality winner was established. The original trainer remains unchanged.

## R2.3 and R2.4 · baselines and replication

The [archived script](../../research_publications/_scripts/baselines.py) uses hashed bigrams and modified-Huber SGD for routing. No matching result verified the claimed 74.6%. The new [CPU run](classical_baselines/run_sparse.py) uses sparse logistic regression, C=1, seed 486 and a training-only vocabulary. [Routing](results/routing_LR.json) obtained .6956 accuracy and .2174 macro F1, versus [.7301 and .3454](results/routing_E0.json) for deployed T5a on the same validation subset. Exposure to historical data differs. [CSAT](results/csat_LR.json) attained .7304 accuracy and .3133 macro F1 with zero two-star recall. Both use all declared classes for macro F1. Process peak memory is cumulative. No valid independent sentiment training and validation pair was available. Three seeds apply to heads only. Historical reproduction, expert ratings and matched full runs remain open.

## Run locally

Use the existing Python 3.11 Phase 2 environment from the repository root with private inputs and local model caches. Keep private outputs access-restricted. Run each command separately and stop on failure. Cohort, cache and analysis commands write local derived artifacts. No command submits annotations.

    $py = '.venv-phase2/Scripts/python.exe'
    $b = 'camera_ready_revision/phase_5b'
    & $py "$b/embeddings/core.py" csat
    & $py "$b/embeddings/cohorts.py"
    & $py "$b/embeddings/core.py" routing
    & $py "$b/embeddings/probe.py"
    & $py "$b/csat_experiments/run.py"
    & $py "$b/csat_experiments/quality.py"
    & $py "$b/classical_baselines/run_sparse.py"
    & $py "$b/gradient_analysis/probe.py"
    & $py "$b/multitask_learning/engine.py"
    & $py "$b/statistical_analysis/analyze.py"
    & $py "$b/tests/check.py"
    & $py "$b/tests/resume.py"
    & $py "$b/logit_adjustment/report.py"
    & $py "$b/figures/plot.py"
    & $py "$b/configurations/package.py"

The [timing ledger](results/timing.json) sums timed GPU-backed sections only. It omits process startup, some checks and CPU work. It is not a hardware utilization trace. The 9.66-hour projection extrapolates six steps to 10,000 for seven runs and three seeds on the current device. It excludes downloads, evaluation, checkpoint I/O and pretrained runs. Measure on the 4050 before scheduling. [Package instructions](configurations/README.md).

## Figures

[Encoders](figures/encoders.pdf) · [Methods](figures/methods.pdf) · [Two-star precision and recall](figures/precision_recall.pdf) · [Confusion matrices](figures/confusion.pdf) · [Sensitivity](figures/sensitivity.pdf) · [Gradient conflict](figures/conflict.pdf) · [Norms and losses](figures/gradient_norms_losses.pdf) · [Training time](figures/time.pdf) · [GPU allocation](figures/memory.pdf) · [Seeds](figures/seeds.pdf) · [Ordinal error](figures/ordinal_error.pdf). Matching PNG files are in the same directory.
