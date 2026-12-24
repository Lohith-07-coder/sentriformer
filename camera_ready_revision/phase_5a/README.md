# Phase 5A · 24 December 2026

## One-person annotation

Run [progress.bat](progress.bat) from Windows to refresh and open the private dashboard. Finish [pilot](http://localhost:8080/projects/1/data), then [150 blind cases](http://localhost:8080/projects/6/data). Use [difficult training cases](http://localhost:8080/projects/7/data) and [random audit](http://localhost:8080/projects/8/data) separately. Avoid consulting Project 3, previous decisions or private predictions during review. The local account can open other projects. Blinding is procedural and enforced at the task level, without separate user permissions.

Only Project 6 contributes primary independent observations. Never pool with Project 2. The two training queues are disjoint subsets of Project 3. Pilot, development, repeats and training decisions never increase the evaluation denominator. The dashboard flags submissions from overlapping original projects. Stop and resolve prior exposures before analysis. Use the [amendment](../phase_4b/label_studio/reduced_validation_protocol.md) for weighting and class coverage safeguards. The 500-record scoring pipeline remains locked. After 150 decisions, run the reduced repeat command to freeze the 100 pairs. Rerun 7–14 days later and again after completing the repeat.

From the repository root use the Phase 2 environment. The first two commands are only needed to verify or restore projects. They never submit ratings.

    .venv-phase2/Scripts/python.exe camera_ready_revision/phase_5a/screen.py
    .venv-phase2/Scripts/python.exe camera_ready_revision/phase_5a/queues.py --create
    .venv-phase2/Scripts/python.exe camera_ready_revision/phase_4b/label_studio/repeat_study.py --reduced

The screen checked all 600 reserved IDs, group IDs and normalized original keys against 3,179,966 training and 176,323 validation rows, including responses. No matches. Historical exposure and semantic paraphrases cannot be excluded. Automated masking checks are not a guarantee of anonymity. Keep the entire private directory access-restricted.

## Training-only diagnostics

[bias.py](bias.py) compares the three stored arrays to the consensus export. [Counts and rates](bias_results.json) use the model's predicted class as denominator. Acceptance means passing silver screening only. Score bins are below .70, .70 to below .90 and .90 or higher. Absent flags have count zero. No sarcasm cue fired. Flags overlap. Only four neutral votes were unanimous and three failed the confidence floor. None failed because of sarcasm. Cardiff and BERTweet may share errors. Of 42 two-to-one decisions, Qwen dissented 27 times, BERTweet eight and Cardiff seven. With zero completed development labels, no calibration parameters were estimated. On completion of development_only.csv, rerun bias.py for exploratory per-predicted-class logistic calibration with at least ten examples and three correct and three incorrect. No automatic release.

[cascade.py](cascade.py) measured one warm sequential pass per arm on the RTX 3050, including tokenization and localhost calls. Device-wide nvidia-smi samples every approximately 0.3 seconds plus endpoint reads include all resident models and can miss brief peaks. No loading time. Single-model coverage uses a .70 floor. The cascade skips Qwen for confident agreeing classifiers passing both entropy and wording checks. Otherwise it runs the original ensemble. Coverage counts decisions, never correctness. [Raw timing report](cascade_results.json).

| Arm | Seconds | Peak MiB | Qwen calls | Covered / 100 | Neutral | Review |
|---|---:|---:|---:|---:|---:|---:|
| Cardiff | 0.47 | 3398 | 0 | 70 | 16 | 30 |
| BERTweet | 0.48 | 3398 | 0 | 77 | 12 | 23 |
| Qwen | 51.72 | 3402 | 100 | 93 | 7 | 7 |
| Full | 54.10 | 3402 | 100 | 41 | 1 | 59 |
| Cascade | 21.81 | 3402 | 40 | 60 | 12 | 40 |

The cascade saved 32.29 seconds (59.7%) in this run. Its 19 extra decisions remain unvalidated. Do not replace the 59-case review queue. No human accuracy estimate is available.

## R2.5 · frozen encoder exploratory validation

[csat.py](csat.py) verifies train and validation digests and canonical joins. The E1 initialization is unavailable and historical T5a exposure is uncertain. No historical checkpoint was used. The new cached MiniLM revision and [full validation metrics](csat_results.json) identify this run. Removed conflicting normalized survey keys (258 training and 18 validation rows). Applied group and text checks and the 600-record guard. Only 273 of 14,959 training cases and 17 of 831 validation cases have two stars. No sealed-test access.

Frozen all-MiniLM-L6-v2 features used attention-masked mean pooling, unit normalization and 128 tokens. Feature construction took 21.91 seconds and 240.4 MiB peak allocated GPU memory. Linear heads used seed 486, 15 epochs, batches of 256 and AdamW at .01. Class weights and adjustment priors came from training only. Adjustment subtracts tau times log prior from CE logits. Focal gamma is two. CORAL uses ordered cumulative thresholds. Select by validation macro-F1. Timings for adjustment reuse the same CE fit. Memory is peak PyTorch allocation.

| Method | Accuracy | Macro F1 | Balanced accuracy | 2★ precision | 2★ recall | 2★ F1 | MAE | QWK | s | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE | .7220 | .2988 | .3225 | 0 | 0 | 0 | .7906 | .5751 | 2.08 | 46.5 |
| Adjust .5 | .7148 | .3373 | .3486 | 0 | 0 | 0 | .7533 | .6191 | 2.08 | 46.5 |
| Adjust 1 | .5271 | .3229 | .3553 | .0476 | .2353 | .0792 | .9651 | .5617 | 2.08 | 46.5 |
| Inverse sqrt | .7088 | .3343 | .3445 | 0 | 0 | 0 | .7665 | .6091 | 1.52 | 46.5 |
| Inverse | .5162 | .3148 | .3402 | .0357 | .1765 | .0594 | .9627 | .5661 | 1.59 | 46.5 |
| Focal | .7244 | .3181 | .3334 | 0 | 0 | 0 | .7822 | .5824 | 1.79 | 46.5 |
| CORAL | .6462 | .3304 | .3282 | .0435 | .1176 | .0635 | .7846 | .6023 | 2.72 | 45.6 |

These are single-seed validation results. The selected setting still misses every two-star case. [Second laptop instructions](rtx4050/README.md) describe new proxy experiments. Run package.py to rebuild the code-only ZIP after checking the cleared splits.
