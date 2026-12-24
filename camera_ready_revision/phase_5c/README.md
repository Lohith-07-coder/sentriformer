# Phase 5C · validation and deployment study

[Matched results](matched_encoder_comparison/table.md) · [Five folds](csat_cross_validation/table.md) · [Figure](figures/matched_cv.pdf) · [Latency tables](quantization/README.md) · [Manuscript audit](reproducibility/manuscript_audit.md) · [Manifest](results/manifest.json)

## Matched heads and robustness

We fitted 24 MiniLM heads using seeds 0, 42 and 123, reusing the matching Phase 5B T5a fits. Each encoder contributes 63 validation results including 39 prior settings derived from CE, with tau zero duplicating CE. All use the same 14,959 cleared training and 831 validation records, score-minus-one targets, deterministic shuffles, 15 epochs, AdamW at .01, batches of 256 and identical metric definitions. Each encoder retains its native tokenizer and pooling. Both cap at 128 tokens. MiniLM uses normalized 384-dimensional means and T5a uses 256-dimensional masked means. Cached source extraction took 21.91 seconds and 240.4 MiB for MiniLM versus 3.07 seconds for the two T5a splits and 205.7 MiB peak. These are earlier measurements. Head-only timing and allocation are in the linked table. Post-hoc rows reuse CE costs.

| Matched method | MiniLM macro F1 | T5a macro F1 |
|---|---:|---:|
| CE | .3019 | .2987 |
| Prior adjustment .80 | .3392 | .3555 |
| Inverse square root | .3288 | .3513 |
| Effective-number weighting | .3129 | .3267 |
| Focal | .3015 | .3028 |
| CORAL | .3328 | .3525 |
| Hybrid .25 / .50 / .75 | .3001 / .3008 / .3014 | .3021 / .3011 / .2999 |

Every paired 95% macro-F1 interval included zero. Of 27 exact paired accuracy tests on singleton validation groups, only E3 seed 123 survived Holm correction (adjusted p=.0274). It did not replicate across seeds. The 17 two-star examples limit precision. The stricter Phase 4 key collapses case, URLs, mentions and punctuation. It identified 827 validation groups and 39 rows also matching training. [Excluding those rows](results/sensitivity.json) leaves 792 cases, 16 two-star. Adjusted macro F1 becomes .3541 for T5a and .3373 for MiniLM. Historical T5a exposure remains unknown. Do not claim encoder superiority.

## Training-only grouped cross-validation

The [fixed rule](csat_cross_validation/design.json) uses highest mean held-out macro F1 followed by lower MAE. No inner search was needed. Tau .80 was fixed from the previous validation sweep, so it is not an independently discovered optimum. We formed 14,641 connected groups by customer group or normalized complaint. We verified that no key or group crosses folds. Each of five stratified folds had 54 or 55 two-star cases. We trained 45 heads, deriving 15 extra prior-adjusted results with fold-local priors. E3 won all five folds. Average accuracy fell 3.28 points from CE, while macro F1 rose .0652 and two-star recall rose 12.21 points. Prior adjustment gave the highest minority recall at lower precision and accuracy.

| Method | Macro F1 ± fold SD | Pooled 95% interval | Two-star precision / recall |
|---|---:|---:|---:|
| CE | .3824 ± .0118 | .3726–.3948 | .3642 / .0390 |
| Prior .80 | .4399 ± .0083 | .4312–.4492 | .1222 / .3174 |
| Inverse square root | .4475 ± .0102 | .4374–.4604 | .1675 / .1611 |
| CORAL | .3799 ± .0052 | .3732–.3876 | .0378 / .0586 |

[Fold results](results/cv.json) and [paired analysis](results/comparisons.json) separate fold variation, seed variation and 1,000 paired resamples of whole groups. Intervals condition on the fitted models. Training-fold reuse and historical exposure mean they cannot estimate new-population generalization. These out-of-fold scores are substantially higher than reconstructed validation. Treat E3 as a follow-up candidate only.

## Local language-model benchmark

[Qwen results](results/qwen.json) · [Fixed prompts](qwen_baseline/benchmark.py) · [Paired routing](results/routing_paired.json)

Qwen 2.5 3B Q4_K_M ran over loopback with seed 486, temperature zero, 2,048 context tokens and 32 generated tokens for structured labels or 64 for replies. Routing and sentiment share 100 validation complaints sampled with seed 486, truncated to 1,200 characters. All came from CFPB, covering 14 of 33 taxonomy labels. T5a and Qwen received the same displayed input, with T5a limited to 256 model tokens. Routing accuracy was 69% versus 20% and macro F1 .2910 versus .0855. The paired accuracy gap was 49 points (2,000 draws, 95% interval 39–59). This is a small source-specific contrast with a trained model and a zero-shot prompt. Sentiment labels agreed 87% without human ground truth.

A separate 100 distinct masked TWCS validation contexts used a 600-character cap. Replies had mean agent-reference unigram F1 .1627 for T5a and .1144 for Qwen. Overlap does not measure factuality or usefulness. The local requests returned no invalid outputs. Qwen took 101.02 seconds total, or about 16.8 minutes per 1,000 comparable three-request units if throughput holds. No expansion was run. Peak sampled device usage was 2,403 MiB. Private checkpoints were resumed after a file lock. The frozen human study was never used in this benchmark.

## Efficiency

All five deployment modes ran in isolated processes on common inputs. See [detailed measurements](quantization/README.md). Timing uses the first 1, 8, 16 or 32 masked contexts and includes four warmups and 100 repetitions per component. Classification includes encoding and all heads, excluding tokenization. Decode uses cached attention on precomputed states for up to eight tokens. Quality uses 48-token greedy drafts with repetition penalty 1.2. Device memory is PyTorch peak allocation. Process high-water marks include libraries, conversion and setup. Small batch percentiles are sensitive to machine load.

Dynamic INT8 converts linear layers except the tied LM projection. Its 24.09 MB file is smaller but single-row median CPU classification rose from 4.00 to 6.94 ms and 48 drafts changed. FP16 reduced model size to 23.36 MB, changed four drafts and had higher single-row GPU latency than FP32. ONNX Runtime CPU ran the encoder and heads in 1.72 ms at batch one, with a PyTorch decoder fallback and an additional checkpoint. At batch 32 it took 107.33 ms versus 61.94 ms for PyTorch FP32 CPU. Do not infer universal acceleration. No deployed weights changed.

## Human studies

The [pilot](http://localhost:8080/projects/1/data) is complete. Use [Project 6](http://localhost:8080/projects/6/data) for the 150 unique judgments and keep the separate 500-record project frozen. Training queues are [Project 7](http://localhost:8080/projects/7/data) and [Project 8](http://localhost:8080/projects/8/data). [Sentiment scoring](sentiment_validation/evaluate.py) checks the completed evaluation and delayed repeat before inference. It excludes ambiguous/unusable gold, reports abstentions as missed decisions in overall metrics, computes coverage, weighted kappa, confusion matrices, per-source scores and within-stratum bootstrap intervals. Brier scores apply to probability vectors, with SST-2 explicitly assigning zero neutral probability. Ten-bin reliability data and ECE are descriptive. Qwen scores are self-reported. The two ensemble rules provide decisions only. Thresholds remain fixed, and only the separate development procedure may fit calibration. Tests used fixtures only.

[Project 9](http://localhost:8080/projects/9/data) remains empty pending complete replies. See the [rubric and import safeguards](human_reply_evaluation/README.md). No human ratings or AI training labels were added.

## Phase 6 integration

On the second laptop place [return_bundle.py](phase6_integration/return_bundle.py) in the extracted Phase 6 root. Run the following after the assigned experiments.

    .\.venv\Scripts\python.exe laptop.py collect
    .\.venv\Scripts\python.exe return_bundle.py

Return phase6-return.zip through an authorized channel. Its allowlist contains aggregate metrics, the registered driver, the schedule and observed digests. The verifier needs more than aggregate.json alone. The private anonymous draft sets for Project 9 are separate. Never include customer text in the results archive.

From the first laptop's repository root run the following with the actual archive location.

    .venv-phase2\Scripts\python.exe camera_ready_revision\phase_5c\phase6_integration\import_results.py private\phase5c\phase6-return.zip

The importer reads JSON and hashes without executing returned code. It checks 30 expected IDs, rejects mismatches and duplicates, merges consistent incremental records and writes versioned tables, figures and reviewer evidence. A present-day hash does not prove what a remote process used historically. Inspect run logs, segment lengths and checkpoint provenance before promoting conclusions. T5 and T5a token losses are tokenizer-specific. Only temporary fixtures were used here.

## Reproduction

Use the existing Phase 2 environment from the repository root, cleared Phase 5 caches, local Qwen via Ollama and the protected project configuration. Keep private outputs in access-controlled storage. The optional ONNX export uses an isolated dependency directory. No Phase 6 training commands are invoked.

    $py = '.venv-phase2/Scripts/python.exe'
    $c = 'camera_ready_revision/phase_5c'
    & $py "$c/matched_encoder_comparison/fit.py"
    & $py "$c/qwen_baseline/benchmark.py"
    & $py "$c/statistical_analysis/compare.py"
    & $py "$c/statistical_analysis/sensitivity.py"
    & $py "$c/statistical_analysis/routing.py"
    & $py "$c/sentiment_validation/evaluate.py" --fixture
    & $py "$c/phase6_integration/import_results.py" --fixture
    uv pip install --target private/phase5c/deps --python $py --no-deps onnx==1.17.0
    & $py "$c/inference_benchmarks/run.py"
    & $py "$c/quantization/report.py"
    & $py "$c/reproducibility/build_paper.py"
    & $py "$c/reproducibility/verify.py"
    & $py "$c/tests/test_outputs.py"

Run serially. The model benchmark skips completed modes, Qwen resumes by input fingerprint and the matched fit reuses completed MiniLM predictions. Cross-validation restarts if explicitly rerun. The measured GPU-backed sections totaled 205.07 seconds (0.0570 hours). This includes local request and synchronization time, excludes unmeasured startup, and is not a utilization trace.
