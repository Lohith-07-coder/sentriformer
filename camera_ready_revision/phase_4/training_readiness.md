# Training readiness · 22 December 2026

**Decision: hold Phase 5 training.** The files are structurally usable, but cross-split text overlap, sentiment provenance and the study exclusion list need explicit controls. No model was trained or evaluated on the sealed test set.

## Release gates

1. Preserve the original and reconstructed snapshots separately. [Inventory](dataset_inventory.json) identifies files by SHA-256. The reconstructed CFPB input contains 17,021,062 records. The 20,022,624-row export has no narratives and was excluded.
2. Review exact and near matches in [the overlap audit](leakage_report.json). Decide and register a deduplication policy using training and development data. Keep ambiguous collisions in quarantine and report exclusions. A new split assignment must be versioned.
3. Apply [the holdout guard](guard_training.py) to every training, augmentation and calibration input before use. Keep the private exclusion manifest with the dataset version. Preserve original IDs and group IDs across transformations. For generated variants, exclude by parent before generation. The legacy trainers do not enforce this guard automatically.
4. Complete independent human ratings and adjudication. Freeze the selection protocol on the separate development sample. Do not use study gold, including the pilot, for training or thresholds. Review sentiment missingness and task provenance before proposing relabelling.
5. Freeze the taxonomy, decoding, initialization, budgets, seeds and validation criteria. Recover original artifacts for historical replication or clearly label experiments on a new version. Only T5a is available. T4d, the E1 training initialization, archived sentiment rows, urgency and historical multi-turn files are absent.
6. Use the [five CSAT arms](csat_experiments.json) only after approval. The archived 2-star test row is descriptive. It must never select a method.

## Reproduction

From the repository root in PowerShell, use the existing Python 3.11 environment. Run one full scan at a time on the 16 GB machine. All intermediate text, indices and return files stay under the Git-ignored private directory. The near-match database and intermediate pairs contain sensitive text. Restrict access and do not share or synchronize them with unauthorized accounts.

```powershell
$py = '.venv-phase2/Scripts/python.exe'
$p = 'camera_ready_revision/phase_4'
New-Item -ItemType Directory -Force private/phase4 | Out-Null
uv pip install --python $py openpyxl duckdb rapidfuzz pymupdf
& $py camera_ready_revision/phase_2/scripts/validate_datasets.py --tasks all --batch-size 16384 --out private/phase4/validation.json
& $py "$p/inventory.py"
& $py "$p/audit.py"
& $py "$p/csat_audit.py"
& $py "$p/tokens.py"
& $py "$p/summarize.py"
& $py "$p/test_annotation.py"
& $py "$p/guard_training.py" sentriformer/data/train.parquet
```

Use a fresh private scratch folder for a different snapshot, including fresh token histograms. For a new study only, run `sample_frame.py` followed by `prepare_sentiment_annotation.py`. Do not regenerate or reshuffle the frozen study.

## Human workflow

Give each rater only their own workbook and [the common guide](annotation_guidelines.md). Use an approved private transfer channel. Collect each pilot before releasing the main round. Keep individual files unchanged under `private/human_annotation/sentiment/returns/`. Never send the private mapping, sample keys, other responses or predictions. Use either XLSX or CSV for each rater.

```powershell
$py = '.venv-phase2/Scripts/python.exe'
$p = 'camera_ready_revision/phase_4'
$d = 'private/human_annotation/sentiment'
$r = "$d/returns"
& $py "$p/validate_human_annotations.py" --stage pilot --files "$r/pilot_annotator_A.xlsx" "$r/pilot_annotator_B.xlsx" "$r/pilot_annotator_C.xlsx"
& $py "$p/validate_human_annotations.py" --stage main --files "$r/sentiment_annotator_A.xlsx" "$r/sentiment_annotator_B.xlsx" "$r/sentiment_annotator_C.xlsx"
```

Resolve disputed rows in a copy of each round’s `results/<stage>/initial/disagreements.xlsx`. Keep the original ratings intact. Save a resolution with a reason in Comments for every disputed item. Repeat the corresponding command with `--decisions "$r/main_decisions.xlsx"` or `--decisions "$r/pilot_decisions.xlsx"`. New results go in the separate final directory. Existing results are protected from overwrite. If all ratings are unanimous and usable, use the initial report directly. Development is an optional separate 50-item exercise on a disjoint sample. To score it, distribute three copies of development_only.xlsx separately and use `--stage development` with those three returns. It is excluded from the 550-item study.

Agreement uses all five choices as nominal categories. Raw pairwise agreement is averaged across the three pairs. Cohen’s κ uses each pair’s marginals, Fleiss’ κ uses the pooled marginals and nominal Krippendorff’s α corrects expected disagreement for finite counts. Undefined ratios are null. A majority vote is only a proposal. Unanimous substantive choices are accepted automatically. Disagreements and unanimous ambiguous or unusable choices require adjudication. Ambiguous and unusable final decisions stay out of gold, with counts retained.

## Teacher comparison

After freezing the main decisions, run `& $py "$p/teacher_comparison.py" --round final` (or `--round initial` only if nothing needs adjudication). Downloading public weights may require network access. Inference is local. No threshold fitting occurs. Retain the original human labels privately.

- [DistilBERT SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) is Apache-2.0, with negative and positive at IDs 0 and 1. It cannot output neutral. The exact archived teacher revision is unknown.
- [CardiffNLP Twitter RoBERTa](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) is CC BY 4.0, with negative, neutral and positive at 0, 1 and 2. Attribute Cardiff NLP and the linked model card. Its English Twitter training makes it a candidate for short posts. Transfer to long financial complaints or e-commerce messages requires measurement.
- Both revisions are pinned and checked against model configuration in [the evaluator](teacher_comparison.py). T5a and optional T4d use the same redacted rows. No performance ranking is available.

Report the full three-class results first. The separate positive/negative gold subset retains neutral predictions as errors. Report coverage, resolved and excluded counts, confusion matrices, per-class and aggregate scores. Inverse inclusion weights describe the eligible sample frame. The 1,000 within-stratum bootstrap draws estimate conditional uncertainty, excluding rater, training and exposure uncertainty. Sparse or singleton strata limit precision.


## Verification and manuscript

The [workbook test](verify_workbooks.ps1) opened all eight files read-only in desktop Excel, tested invalid and valid selections in each of three dropdowns and checked the two counters. It discarded test edits. The 1,650 rating slots remain blank. The fixture test verified agreement and gold export on invented data only. Human outcomes are pending.

The [separate copy](manuscript/main.pdf) was generated by [manuscript.py](manuscript.py) and compiled with Tectonic 0.17.0 using the command below. Running the generator again replaces the working copy, so preserve subsequent manual revisions first.

```powershell
tectonic --untrusted --keep-logs camera_ready_revision/phase_4/manuscript/main.tex
```

The [render audit](manuscript_checks.json) found eight pages, 24 rendered entries, zero undefined references, no overfull boxes and no out-of-page text blocks. Review font substitutions and underfull lines visually before release. No authoritative page limit was supplied. The 24 [reference title checks](reference_checks.json) use Crossref, original proceedings, publisher pages and dataset repositories. This verifies source identity, not every claim in each paper. The shorter literature review removes the unused model catalogue, sampler survey and broad preregistration claims. Matched pretrained superiority, independent teacher validity and expert-rated usefulness remain unsupported and must not be claimed. The copy preserves the author block.
