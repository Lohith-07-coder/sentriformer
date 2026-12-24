# SentriFormer + SentriMail

**SentriFormer** is a compact (11.65M-parameter) multi-task encoder–decoder Transformer, trained from scratch on customer-support data. One model does 33-class complaint routing, sentiment analysis and CSAT (satisfaction) prediction, and drafts support replies.
**SentriMail** is a human-in-the-loop complaint-management web app (FastAPI + MongoDB) that uses SentriFormer for triage and admin-reviewed draft replies.

Each project has a research paper (IEEE two-column) in [`research_publications/`](research_publications/):
[SentriFormer paper (PDF)](research_publications/SentriFormer_Paper/paper.pdf) ·
[SentriMail paper (PDF)](research_publications/SentriMail_Paper/paper.pdf) ·
[summary](research_publications/FINAL_RESEARCH_SUMMARY.md)

## ICRFCS-2027 Research Revision

[Phase 5C validation and deployment results](camera_ready_revision/phase_5c/README.md) include matched frozen heads, grouped cross-validation, local Qwen comparisons, CPU and GPU timings, and [Phase 6 return instructions](camera_ready_revision/phase_5c/README.md#phase-6-integration). The [active blind study](http://localhost:8080/projects/6/data) uses 150 selected complaints. The [reply study](camera_ready_revision/phase_5c/human_reply_evaluation/README.md) is waiting for all five drafts per context. No Phase 6 findings have been assumed.

Paper **ICRFCS-486** is under revision following 11 reviewer comments. The core corpus has been reconstructed and checked. Historical model scores below refer to the original research splits. Five reporting corrections are complete in the [camera-ready working copy](camera_ready_revision/phase_4/manuscript/main.pdf). Six comments remain open. See the [Phase 4 quality report](camera_ready_revision/phase_4/dataset_improvement_report.md) and [annotation and training instructions](camera_ready_revision/phase_4/training_readiness.md).

**[Research progress](RESEARCH_PROGRESS.md) | [Detailed reviewer responses](REVIEWER_RESPONSES.md)**

[Compliance dashboard](./REVIEWER_RESPONSES.md#reviewer-compliance-dashboard) | [Reviewer 1](./REVIEWER_RESPONSES.md#reviewer-1) | [Reviewer 2](./REVIEWER_RESPONSES.md#reviewer-2) | [Reproduction](./REVIEWER_RESPONSES.md#reproducibility-and-experimental-evidence) | [Remaining work](./REVIEWER_RESPONSES.md#remaining-research-and-implementation-tasks)

| Area | Revision status |
|---|---|
| Research audit | Complete, 11 concerns traced |
| Environment verification | Architecture, tokenizer and T5a inference passed |
| Dataset recovery | Four core inputs available, historical splits and earlier checkpoints missing |
| Dataset preprocessing | Complete, 12 core Parquet files |
| Dataset quality validation | Full scan complete, 419 exact train–test texts need review |
| Model improvement | Frozen encoder comparisons complete, full training results pending |
| Baseline comparisons | Matched pretrained comparisons pending |
| Human evaluation | Single-rater sentiment interface ready, human ratings and separate reply review pending |
| Camera-ready manuscript | Separate eight-page PDF compiled with 24 references |

## Local Label Studio

For the single-annotator study, use the [one-click Windows launchers and guide](camera_ready_revision/phase_4b/label_studio/README.md). Run setup and import once on a new local installation with the private study files. On this workstation, double-click [start_label_studio.bat](camera_ready_revision/phase_4b/label_studio/start_label_studio.bat) and open [Label Studio](http://localhost:8080). The pilot contains 50 blind tasks and the main study contains 500. The 50 development records remain separate.

The local benchmark produced 100 paired training suggestions. None were accepted or imported. Human sentiment results and expert reply ratings remain pending. All credentials, customer text, databases and exports must stay private.

## Results

| SentriFormer (sealed test set, scored once) | Value |
|---|---|
| Routing accuracy, 33 classes (n = 123,229) | **73.7%** (majority baseline 27.2%), weighted-F1 0.737, ECE 0.055 |
| Sentiment (n = 20,453) | **88.1%** accuracy, macro-F1 0.758 |
| CSAT, 1–5 stars (n = 870) | 72.4% exact, **82.0% within ±1 star** |
| Replies that loop the customer back to a portal | **31.3% → 0.7%** |
| Deployed T5a: broken-link replies / generic phrasing (validation, pre-registered replication) | 5.8% → **0.4%** / 25.8% → **16.6%** |
| Latency, laptop CPU | 30 ms all classification heads, 275 ms including reply |

The full experiment history, including rejected experiments (label-smoothing collapse, MMI decoding, PMI filter, neuron steering, urgency head), is in [`sentriformer/wsp_runs/WSP_FINAL_REPORT.md`](sentriformer/wsp_runs/WSP_FINAL_REPORT.md) and the `*_DECISION.md` files.


**All training and metric figures** (tokenizer, pre-training, multi-task/SFT training curves, confusion matrices, CIs): [`docs/figures/training_and_metrics/`](docs/figures/training_and_metrics/README.md) · raw-data analysis: [`docs/data_analysis/`](docs/data_analysis/README.md)

## Repository layout

```
sentriformer/            model package
  model/                 encoder, decoder, attention, multi-task heads
  tokenizer/             byte-level BPE (16k) + benchmark of 16k/24k/32k vocabularies
  corpus/                SentriCorpus build: extract, clean, dedup, group-aware split
  training/              pre-training (span corruption) and M-series task training
  wsp/                   Phase-T training (train_v2.py), evaluation harness, inference.py
  wsp_runs/              experiment records: criteria, decisions, metrics, training curves
    FINAL_T5a/           deployed checkpoint (sentriformer_t5a.pt, 46.7 MB) + model card
  results/               plots and reports from pre-training and the M-series
  evaluation/            behavioural audit scripts
  scripts/               data inspection and plotting utilities
apps/sentrimail/         complaint-management web app (FastAPI, Jinja2, MongoDB)
legacy/model_training/   earlier T5-small pipeline (code only, superseded)
docs/                    data sources, project reports, architecture diagram
research_publications/   both papers (LaTeX + PDF), evidence, verification reports, benchmark scripts
```

## Quick start

```bash
pip install torch transformers tokenizers pyarrow numpy
# analyse one complaint with the deployed model
python -I sentriformer/wsp/inference.py "My card was charged twice and I still have no refund."
```

SentriMail:

```bash
cd apps/sentrimail
pip install -r requirements.txt torch
cp .env.example .env      # set MONGODB_URI and the optional SMTP settings
python run.py             # http://localhost:8088
```

SentriMail loads SentriFormer from `../../../sentriformer` relative to `app/` (this repo's layout). Set `SENTRIFORMER_DIR` to override it. Without SentriFormer, the app falls back to DistilBERT, rules and templates.

## Rebuild the training corpus

Run from the repository root. The four inputs go under `rawdata/`. The files and generated splits are excluded from Git.

| Input | Local path | Download |
| --- | --- | --- |
| CFPB complaints | `rawdata/complaints.csv` | [Pinned bulk CSV archive](https://huggingface.co/datasets/vivekkopthsd/cfpb-consumer-complaints/resolve/280afed1c919ffc14802e0771b895da323b86a48/complaints.csv.zip) |
| Twitter Customer Support | `rawdata/twcs.csv` | [Kaggle TWCS](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter), extract `twcs/twcs.csv` |
| Customer satisfaction | `rawdata/archive (1)/Customer_support_data.csv` | [Kaggle customer support](https://www.kaggle.com/datasets/akashbommidi/customer-support-data) |
| Bitext | `rawdata/bitext.csv` | [Training CSV](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv) |

The live CFPB ZIP downloaded on December 22, 2026 lacked the required `Consumer complaint narrative` column. The pinned mirror contains an earlier snapshot with 17,021,062 rows. Its splits differ from the September 2026 paper dataset. Use the original splits to reproduce published scores.

```bash
python -m pip install pandas==2.3.3 pyarrow==19.0.1
python -m sentriformer.corpus.build_corpus
```

The builder normalizes Unicode and whitespace, filters unusable text, removes normalized duplicates and reconstructs Twitter conversations. It excludes replies flagged as deflections from dialogue targets. A deterministic group hash assigns approximately 90% to training and 5% each to validation and testing. The builder checks for shared group IDs before exporting Parquet.

Rerunning replaces the local splits. Each of `train`, `val` and `test` produces JSONL and Parquet under `sentriformer/data/` and separate `classification_*`, `dialogue_*` and `csat_*` Parquet files under `sentriformer/data/supervised/`. See `sentriformer/data/corpus_stats_local.json` for counts and group overlap. The checked-in `corpus_stats.json` describes the original experiment.

The December 22, 2026 rebuild produced **3,533,185 distinct record IDs** with zero group IDs shared across splits. Task subsets overlap, so their counts are not additive.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Full corpus | 3,179,966 | 176,323 | 176,896 |
| Classification | 2,214,255 | 122,701 | 122,958 |
| Dialogue | 893,795 | 49,550 | 49,866 |
| CSAT | 15,217 | 849 | 870 |

## Data and licence notes

- **No dataset text is included.** The raw corpora are public; see [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for sources: CFPB Consumer Complaint Database, Twitter Customer Support (Kaggle), Bitext, and a Kaggle e-commerce support set. Result files that embedded model outputs or reference replies were published as numeric-only `*_numeric.json` copies.
- The model weights were trained partly on TWCS, which is licensed **CC BY-NC-SA 4.0**. Treat the checkpoint as **non-commercial / research use only**.
- `apps/sentrimail/app/auth.py` seeds demo accounts with demo passwords. Change them before any real deployment.

## Known limitations (also stated in the papers)

- The deployed T5a checkpoint has been evaluated on validation data only. The sealed-test numbers above belong to its parent, T4d.
- There is no human evaluation of replies and no SentriMail user study. All runs use a single seed.
- The urgency head is not learned (do not use it).
- Some legacy figures and tables in `docs/reports/research_comparative_evaluation.md` and `sentriformer/results/research_plots/` (efficiency comparison fig4, department matrix fig5) use hard-coded values that were **not measured**. They are kept for history only; use the papers for verified numbers.

For training-only suggestions, run [AI annotation](camera_ready_revision/phase_4b/label_studio/run_ai_annotation.bat) and open [Project 3](http://localhost:8080/projects/3/data). The [review guide](camera_ready_revision/phase_4b/label_studio/README.md#ai-prediction-review) covers checkpoint recovery and private CSV, JSON and Parquet exports. AI suggestions are excluded from human evaluation.
For the three-model review queue, see [ensemble setup and blind evaluation safeguards](camera_ready_revision/phase_4b/label_studio/README.md#three-model-automation).
