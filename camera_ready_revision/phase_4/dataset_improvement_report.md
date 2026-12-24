# Phase 4 dataset quality report

**22 December 2026 · ICRFCS-486.** The [September archive](../../sentriformer/data/corpus_stats.json) describes 3,538,711 canonical records. The December reconstruction has 3,533,185, including 3,179,966 training, 176,323 validation and 176,896 test records. These are separate versions. No model scores were measured on the reconstruction.

## Population, missingness and overlap

[Inventory and SHA-256 values](dataset_inventory.json) cover the four raw inputs, alternate CFPB file, ZIPs, core Parquet files, label map, tokenizer and deployed weights. The original inputs for this rebuild were 17,021,062 CFPB rows, 2,811,774 tweets, 85,907 support tickets and 26,872 Bitext examples. The 20,022,624-row live CFPB export omitted the narrative and was excluded. See [input provenance](../../README.md#rebuild-the-training-corpus). All twelve Parquet files have the expected split sizes. Canonical text and all CSAT targets are populated. Missing responses are expected for complaint-only records and suppressed deflections. A missing response must never be interpreted as neutral sentiment.

![Retained source counts](../../docs/reviewer_revision/phase_4/sources.png)

*Figure 1. Canonical records after source-specific extraction. Supervised subsets overlap and do not add to the total.*

The [audit](leakage_report.json) uses split order train–validation, train–test and validation–test. Distinct shared input keys are counted once per pair. All 3,533,185 original ID strings are distinct, so no two canonical rows are identical across all columns. Direct string comparison resolved a 64-bit ID hash collision. Other hashed comparisons are screening estimates.

| Match definition | Train–val | Train–test | Val–test |
|---|---:|---:|---:|
| Canonical group | 0 | 0 | 0 |
| Exact input text | 424 | 419 | 119 |
| Lowercase and collapsed whitespace, Phase 2 | 473 | 456 | 130 |
| ASCII letters and digits, punctuation collapsed | 2,261 | 2,272 | 379 |
| Candidate near pairs, separate metric | 24,043 | 24,097 | 1,336 |
| Exact dialogue context | 396 | 406 | 115 |
| Exact classification or CSAT input | 0 | 0 | 0 |

The [screening script](audit.py) stores normalized text privately, removes handles and digits for similarity screening, and compares neighboring strings within shared 32-character prefix or suffix blocks of 2–100 records. It requires at least 45 characters, a shorter/longer ratio of at least 0.9 and RapidFuzz ratio ≥95. Counts refer to distinct candidate text pairs, not affected records or verified leaks. The method misses some matches and can flag boilerplate. More aggressive normalization discards non-Latin characters, punctuation and emoji, so inspect collisions before merging. No evaluation task should discard difficult rows based on model performance.

Within training, 8,506 canonical inputs repeat exactly beyond their first occurrence. The corresponding dialogue count is 8,060. There are 1,383 normalized routing keys and 72 normalized CSAT keys with multiple targets across splits. Dialogue has 4,263 normalized contexts with multiple answers, which can be legitimate. Eight normalized canonical keys span multiple sources. Verify source, context and category before declaring label errors. The corpus builder deduplicates Twitter pairs, so distinct responses can retain the same input. Group separation alone is insufficient.

## Token load

[Full counts and histograms](token_statistics.json) use the 16,000-entry tokenizer on each canonical record once. Following [pretraining input construction](../../sentriformer/training/pretrain_dataset.py), nonempty response text follows a spaced `</s>` separator. No extra special tokens or padding are inserted. The cap is 512 before span corruption. Percentiles use nearest ranks. The retained training count is the effective content for one complete pass before corruption, sampling or dropped batches. Padding estimates assume fixed 512 positions. Actual dynamic batch padding depends on batch order and corruption.

| Population | Before cap | After cap | Mean | Median | P90 | P95 | P99 | Truncated | Fixed padding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| total | 688,530,150 | 594,704,986 | 194.9 | 107 | 428 | 609 | 1186 | 7.12% | 67.13% |
| train | 619,664,931 | 535,292,413 | 194.9 | 107 | 428 | 608 | 1187 | 7.11% | 67.12% |
| val | 34,478,334 | 29,707,050 | 195.5 | 107 | 431 | 610 | 1192 | 7.17% | 67.09% |
| test | 34,386,885 | 29,705,523 | 194.4 | 106 | 427 | 610 | 1177 | 7.11% | 67.20% |
| cfpb | 617,079,048 | 523,255,962 | 252.6 | 172 | 520 | 719 | 1386 | 10.29% | 58.17% |
| twcs | 67,755,966 | 67,754,043 | 64.6 | 63 | 94 | 107 | 143 | 0.00% | 87.38% |
| customer_support | 249,744 | 249,615 | 14.7 | 8 | 32 | 46 | 94 | 0.01% | 97.12% |
| bitext | 3,445,392 | 3,445,366 | 141.9 | 118 | 238 | 284 | 397 | 0.01% | 72.28% |

![Token histogram](../../docs/reviewer_revision/phase_4/tokens.png)

*Figure 2. Untruncated sequence lengths with a logarithmic count axis. The rightmost bin pools long inputs.*

## Routing

[All 33 classes](routing_distribution.csv) include original IDs, split counts, normalized unique training inputs, class share, maximum-to-class ratio, archived precision, recall, F1, support and individual actions. All observed labels are in the original taxonomy. The model’s historical prediction counts are separate from reconstructed support.

![Routing imbalance](../../docs/reviewer_revision/phase_4/routing.png)

*Figure 3. Log-scale training counts by queue. Orange indicates a historical zero-recall class.*

App/website has only ten training records. The largest class has 60,894.5 times as many. For the 12 historically zero-F1 queues, verify definitions and genuine coverage first. Investigate whether sparse legacy products can be handled hierarchically while preserving the operational 33 labels. Compare existing inverse-square-root weights with controlled focal loss and balanced batches. For rare queues, prefer targeted genuine examples after privacy review. Any future augmentation must remain training-only, retain parent IDs, pass holdout checks and have a matched ablation. No synthetic records were added.

## Sentiment provenance and human validation

[Source matrix](sentiment_distribution.csv) uses [archived origin totals](../../sentriformer/wsp_runs/data/aux_data_report.json) and saved T4d [validation](../../sentriformer/wsp_runs/eval_full/T4d_val/metrics.json) and [test](../../sentriformer/wsp_runs/eval_full/T4d_test/metrics.json) supports. Rows for all, distilled total and component sources overlap. Blank cells mean unavailable. A zero means a known count or structural impossibility. Reconstructed sentiment is entirely unlabelled, including all four sources. No original row-level sentiment Parquet, teacher output cache or exact teacher revision was recovered.

![Archived sentiment distribution](../../docs/reviewer_revision/phase_4/sentiment.png)

*Figure 4. Historical three-class label proportions across the auxiliary splits.*

![Label origin](../../docs/reviewer_revision/phase_4/provenance.png)

*Figure 5. Historical teacher and human origin proportions. These are distinct from annotation quality.*

The [legacy distiller](../../legacy/model_training/distill.py) uses binary SST-2 with 512-token truncation. [Auxiliary construction](../../sentriformer/wsp/build_aux_labels.py) combines distilled complaints with human GoEmotions data, excludes surprise, maps emotion labels and filters text overlap. The [T4d log](../../sentriformer/wsp_runs/train/T4d/train_log.txt) records 341,451 sentiment training rows, consistent with the report. These artifacts support the stated pipeline but do not authenticate individual predictions. Exact recreation requires the missing legacy files, earlier dialogue splits and pinned model state. The script also refuses to overwrite the existing output directory.

Teacher labels comprise 315,694/341,451 training rows (92.46%) and 17,441/20,453 test rows (85.27%). Historical accuracy was 88.1% mixed and 63.7% on human labels, a 24.4-point gap using displayed values. Human negative recall was 102/595 (17.14%), including 397 negatives predicted neutral. Distilled gold contains zero neutral cases, although T4d predicted neutral 106 times on that subset. Because source and label coverage vary together, these findings cannot establish complaint reliability or prove missing neutral supervision caused errors. Use the same independently labelled messages for both teachers and the deployed checkpoint.

### Study population

| Round | CFPB | Twitter | E-commerce | Distinct category or brand values |
|---|---:|---:|---:|---:|
| pilot | 31 | 14 | 5 | 25 |
| main | 323 | 157 | 20 | 82 |
| development | 31 | 14 | 5 | 27 |

From 176,896 test rows, 123,000 met source, turn and length criteria and 82,094 remained in the eligible frame. Each rater receives 50 pilot and 500 main items in independently shuffled order. The 50 development items are separate.

The [screen](sample_frame.py) starts with reconstructed test rows, excludes generated Bitext, uses initial inbound Twitter turns, and limits original length to 25–1,250 characters. It screens normalized input against reconstructed training and validation inputs and responses, masks identifiers and rare tokens, and removes repeated groups, duplicate redacted text and similar prefixes. The prior checkpoint may also have encountered text through other dataset versions or supervised tasks. The [sampler](prepare_sentiment_annotation.py) stratifies by source, length and contrast/question cues. These cues are sampling features, not labels. Categories are monitored rather than guaranteed proportional representation. A frozen disjoint development set is reserved separately. No teacher or model outputs appear in rater files. Historical model exposure is unknown. This is a held-out reconstruction study, not proof of an unseen historical test set.

The frame excludes long, highly redacted and later-turn messages. Masking can alter tone. Verify privacy privately before distribution. Square-root allocation oversamples small strata. For stratum h with eligible population N and stage allocation n, the marginal inclusion probability is n/N and the design weight is N/n. Weights apply only to the eligible frame. Human results are pending. See [return instructions and agreement definitions](training_readiness.md).

## CSAT

[Split distributions and historical performance](csat_distribution.csv) show 4,032 / 283 / 484 / 1,339 / 9,079 training ratings from one through five stars. Validation has 222 / 19 / 32 / 73 / 503 and test has 217 / 16 / 17 / 88 / 532. The [dataset loader](../../sentriformer/training/train_csat.py) reads text and maps stars to zero-based targets. The [trainer](../../sentriformer/wsp/train_v2.py) applies inverse-square-root weighting, giving two stars roughly 5.66 times the weight of five despite a 32.08-fold frequency gap. Target score and post-contact metadata must stay outside model inputs. Review explicit rating mentions and redacted duplicates before retraining.

![CSAT counts](../../docs/reviewer_revision/phase_4/csat.png)

*Figure 6. Reconstructed star frequencies, with the historically missed rating highlighted.*

[Raw survey audit](csat_audit.json) found 57,151 empty remarks after cleaning. Of 17,314 nonempty normalized keys, 927 repeat and 354 have multiple scores. Matching these keys to retained inputs flagged 258 training, 18 validation and 18 test rows. Shared generic wording may represent different transactions. Review before removing or changing any targets. A rating-phrase screen found 24 training and one validation candidate, and none in test. This screen cannot establish leakage on its own. All retained ratings are present and in range.

Historical T4d accuracy was 72.41%. The 16 true two-star ratings were predicted as 1/2/3/4/5 stars on 4/0/2/1/9 occasions respectively. Only six errors were adjacent, and nine were three levels away. The sole two-star prediction came from a four-star case. Precision, recall and F1 were zero. This pattern motivates the [ordinal and imbalance controls](csat_experiments.json). Do not select a loss on these test outcomes. Compare using validation macro-F1 with MAE, ordinal agreement and rare-rating uncertainty.

## Expansion decision

| Option | Decision and evidence |
|---|---|
| Keep 3,533,185 rows | Retain as an immutable reference. Resolve cross-split matches before training. |
| Improve labels and specific queues | Preferred. Validate sentiment independently, collect genuine low-rating and minority examples and audit dialogue roles. |
| Expand to 5 million | No evidence that broad additions address teacher bias, near duplicates or sparse queues. Require a source-specific validation study first. |
| Expand to 10 million | Defer. More of the same distribution can amplify imbalance and increases processing costs without establishing quality. |

No expansion, model training, threshold tuning, sealed-test scoring or bulk relabelling took place.
