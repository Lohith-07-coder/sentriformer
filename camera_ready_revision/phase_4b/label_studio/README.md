# SentriFormer · local sentiment annotation

## Active study · 24 December 2026

Use the [Phase 5A dashboard and instructions](../../phase_5a/README.md). After Project 1, use Project 6 for the 150 selected cases. Leave Projects 2 and 3 untouched. The original 500-record workflow below is archived.

## Original workflow

1. Double-click [start_label_studio.bat](start_label_studio.bat). Keep the server local. The default [login](http://localhost:8080/user/login/) uses a generated account. In File Explorer open the repository’s `private\label_studio\.env` in Notepad. Use the values after `LABEL_STUDIO_USERNAME=` and `LABEL_STUDIO_PASSWORD=`. Never paste this file into chat or a report. No separate API token is needed.
2. Open the [pilot](http://localhost:8080/projects/1/data) and click **Label All**. Read the customer's message. Pick one sentiment and one confidence, optionally give a short reason, then **Submit**. Submit before closing the tab. Drafts and skips do not count as completed. Resume from unlabelled tasks. The local database persists between sessions.
3. Finish 50 pilot decisions, review the rubric and freeze it. Then open the [main study](http://localhost:8080/projects/2/data) for 500 additional decisions. Ignore any earlier spreadsheet judgments. Only the frozen Annotator A CSV text and anonymous IDs were imported. Two prior pilot spreadsheet entries remain in Excel only. Never use AI suggestions or consult another decision during either round.
4. Double-click [check_annotation_progress.bat](check_annotation_progress.bat) for counts. [export_annotations.bat](export_annotations.bat) takes a private snapshot at any point. For tomorrow, use the start launcher again. Do not reinstall or reimport routinely.
5. Use the [training project](http://localhost:8080/projects/3/data) for AI suggestions only. Keep all labels unaccepted until independent development validation and review. These links use the IDs on the original local installation. On a fresh machine use the project links printed by the import launcher.

## Short rubric

| Key | Choice | Example |
|---|---|---|
| 1 | Positive | Thank you for resolving my refund issue quickly. |
| 2 | Negative | My payment was deducted twice and nobody responded. |
| 3 | Neutral | What is the current status of my application? |
| 4 | Ambiguous | The delivery was late but the service was excellent. |
| 5 | Unusable | XXXX XXXX 1234 |

Use **High**, **Medium** or **Low** confidence (configured shortcuts 6–8). Click controls if a shortcut conflicts with browser settings. A polite complaint can still be negative. A factual question alone is neutral. Use Ambiguous for competing interpretations, Unusable for insufficient customer context. Keep notes free of identifiers. Stop and flag a sample privately if personal data survived masking. The [detailed practice guide](../../phase_4/annotation_guidelines.md) supplies more examples. Its three-person spreadsheet procedure is superseded for this study.

## Data and reproducibility

The [setup launcher](setup_label_studio.bat) requires uv and Python 3.11. It installs [pinned packages](requirements.txt) in `.venv-labelstudio` and checks dependencies. [Start](local.py) chooses the first available local port from 8080 on first use and stores it in the ignored configuration. [Import](import_annotation_tasks.bat) checks A CSV/XLSX rows, IDs, exclusions, text, groups and direct identifier patterns against the frozen private mapping. Close Excel for the full cross-check. A locked workbook falls back to CSV plus mapping. The 50 development records never enter either project. Duplicate IDs, unexpected rows, changed text and existing predictions stop import. The [interface](sentiment_interface.xml) requires both choices. The [REST client](create_projects.py) uses the local session and CSRF protection, without environment proxies. See the official [server options](https://labelstud.io/guide/start), [project API](https://api.labelstud.io/api-reference/api-reference/projects/create), [task import](https://api.labelstud.io/api-reference/api-reference/projects/import-tasks) and [task listing](https://api.labelstud.io/api-reference/api-reference/tasks/list).

Keep the entire `private/label_studio/` folder restricted. It includes credentials, SQLite data, logs, redacted messages and model outputs. Back it up securely with the server stopped. Git exclusion does not disable file synchronization. Check OneDrive and device sharing settings. Never expose the development server on a public interface.

### Export, repeat and evaluate

The [exporter](export_annotations.py) saves full timestamped snapshots under `private/label_studio/exports/history/` before refreshing current JSON, CSV, exclusions and progress. Historical raw JSON preserves drafts, skips and annotation timestamps. Use the snapshot selected by `latest.json`. Duplicate submissions, altered inputs, model predictions, invalid choices and missing task IDs fail validation. Missing choices count as unfinished. The main gold Parquet requires 500 valid submissions. Only Positive, Negative and Neutral enter gold. Ambiguous and Unusable remain separate. If a project was edited after a complete export, refresh before scoring.

For offline fallback export **all tasks** in native Label Studio JSON including unfinished tasks to `private/label_studio/manual/pilot.json` and `main.json`. Run from the repository root in PowerShell.

```powershell
.venv-labelstudio/Scripts/python.exe camera_ready_revision/phase_4b/label_studio/export_annotations.py --manual private/label_studio/manual
```

After finishing the main round, run [repeat_annotation.bat](repeat_annotation.bat). Run again 7–14 days after the last submission. The first eligible run creates a separate 100-item shuffled project with new anonymous IDs and no previous decisions. After submitting repeats, rerun it for agreement, nominal Cohen’s κ and a private disagreement CSV. Do not change the original decisions or consult the mapping. This measures single-rater consistency only. It does not establish agreement across people or expert quality of generated replies.

[evaluate_annotations.bat](evaluate_annotations.bat) refreshes exports and scores only complete genuine main labels. The existing Phase 2 environment executes the offline [comparison](evaluate_models.py) using cached SST-2, pinned CardiffNLP, local Ollama Qwen 2.5 3B, T5a and T4d when available. The snapshot’s `models/` folder contains JSON, CSV and a chart. It reports per-class scores and confusion matrices, accuracy, balanced accuracy, macro and weighted F1, coverage, abstentions and human–model agreement. The [Phase 4 metrics](../../phase_4/teacher_comparison.py) include 1,000 stratified bootstrap draws for frame-weighted intervals. Full three-class results are primary. SST-2 has no neutral output. A secondary comparison restricts the gold population to positive and negative while counting neutral predictions as errors. Unavailable models are reported separately. No tuning on the evaluation set.

### AI workflow and evidence

[benchmark_training.bat](benchmark_training.bat) resumes the local [100-item benchmark](ai_preannotation.py). It requires the Phase 4 vocabulary, frozen exclusion keys, local Cardiff model under `private/label_studio/models/cardiff` and Ollama with `qwen2.5:3b`. Only reconstructed training tickets qualify. The script excludes study IDs, groups and normalized keys, screens held-out text and responses, and masks the prompts. It samples from an initial eligible training pool, so these results are diagnostic. No user-facing predictions are written into either blind project.

The local checkpoint stores sample fingerprint, source IDs, Cardiff revision, Ollama model digest, paired predictions, model agreement, probability vectors, self-reported confidence and GPU memory samples. The private training review queue prioritizes disagreements. The benchmark launcher alone does not import the queue. Review model suitability on disjoint development data before considering any training labels.

On 23 December 2026 the models agreed on 65 of 100 training tickets and disagreed on 35. Mean Cardiff maximum probability was 0.781 and mean Qwen self-reported confidence was 0.891. These quantities have different meanings and cannot establish calibration or accuracy. Zero labels were accepted. [Cardiff model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) · [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs).

### Verification

Label Studio CE 1.23.2 passed dependency checks. The localhost Chrome session reached the pilot and its Label All button. Repeating import added zero tasks. [The live fixture test](test_integration.py) created and removed its own synthetic project and checked submission, skip, export, missing IDs, duplicate answers, changed text, invalid labels, missing confidence and prediction contamination. Manual JSON fallback, metric fixtures, Git exclusion and the incomplete-evaluation gate were checked separately. Genuine human results and the delayed repeat are pending.

## AI prediction review

Start Label Studio and Ollama, then run [run_ai_annotation.bat](run_ai_annotation.bat) from this folder with the Phase 2 environment and cached models described above. Use one instance at a time. The [publisher](publish_training.py) uses the same 100 screened training examples as the benchmark. It never submits annotations. The models are independent suggestions, with Cardiff as the primary display and Qwen as a second opinion. Neither score estimates verified accuracy.

Filter the training data manager by `review_priority` equal to `urgent`. An urgent task has different model labels, either score below 0.70, or a gap below 0.15 between the two highest Cardiff probabilities. These are provisional triage thresholds. All other tasks still need standard review. Keep this queue separate from all blind studies and training releases.

Rerun the same launcher after an interruption. It rechecks the sample and model fingerprint, resumes Qwen after each saved response and reuses completed Cardiff scores. Imports run in batches of 20. Each batch is checked against the API by sample ID, text, model, label and score. Existing matches are skipped. Unexpected tasks or edited predictions stop publication for inspection. Preserve the database and checkpoints.

Private outputs under `private/label_studio/training/assisted/` include benchmark.json, progress.json, report.json and predictions.csv, predictions.json and predictions.parquet. The report describes the last completed run. Pending AI work and human submissions are separate counts. Keep these files and the local .env out of shared folders and version control. If the login file is lost, restore it from a secure backup for the same database. The generated example.org account has no recovery mailbox.

## Three-model automation

Run [run_ensemble.bat](run_ensemble.bat) after the paired training import. The launcher needs the Phase 2 environment, local Ollama, the paired checkpoint and the BERTweet directory under private/label_studio/models/bertweet. Download config.json, pytorch_model.bin, vocab.txt, bpe.codes, tokenizer_config.json and special_tokens_map.json from the [pinned upstream revision](https://huggingface.co/finiteautomata/bertweet-base-sentiment-analysis/tree/924fc4c80bccb8003d21fe84dd92c7887717f245). Store the commit ID in a plain ASCII file named revision. The observed weights SHA-256 is a481474183bf0ca80b485cd8d8dd5f0811fcce3c5ecef84c3ca180ed54918771. The upstream classifier uses SemEval 2017 English tweets and NEG, NEU, POS. Review source terms before reuse. The tokenizer uses its default normalization off and truncates at 128 tokens. Batches of eight run on CUDA when memory permits. Reruns use the input-bound cache and restore missing predictions. Use one writer at a time.

Open [training](http://localhost:8080/projects/3/data) for paired, BERTweet and silver-v1 predictions. Abstain has an empty prediction result and a version suffix. Existing review_priority fields still describe the two-model run. Use B_difficult.csv and C_random_audit.csv in private/label_studio/ensemble for the new ordering. Search by sample_id. The training-only silver_candidates.parquet includes masked text. Keep all exports private, including any OneDrive copies. No training approval follows from a vote.

All-different votes or minimum scores below 0.50 abstain. Other nonunanimous votes, minimum below 0.70, normalized maximum classifier entropy above 0.75 or mixed/sarcastic wording cues produce Ambiguous. Remaining votes are silver candidates. Confidence is the minimum reported score, an uncalibrated screening statistic. Priority adds three times normalized vote entropy, twice one minus minimum score, maximum normalized classifier entropy, one per mixed or sarcasm cue and 0.5 for a voting plurality below one third of the sample. Text rules can miss irony or flag ordinary wording. Entropies use base three. Qwen supplies no probability vector.

The [automated benchmark](http://localhost:8080/projects/5/data) stays empty until pilot, main and the delayed repeat are complete. Rerun after repeat completion to generate separate evaluation-only predictions. Never tune or train on them. [Reduced validation](reduced_validation_protocol.md) is active in Project 6.
