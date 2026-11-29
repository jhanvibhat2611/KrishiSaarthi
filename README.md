# KrishiSaarthi

A local multilingual agricultural **evidence finder** for English, Hindi and
Hinglish questions. The application uses pinned multilingual E5 and displays
source passages with document/page citations. The default local launcher also enables
optional source-linked summaries in English, Hindi and Hinglish: 26 topics across
five crops, matched by a controlled paraphrase grammar. These are AI-prepared
translations pending human review, not unrestricted LLM-generated answers.
Experimental Direct/RAG and local Qwen results remain separate.
Optional application-only topic ranking recognizes English, Hindi and Hinglish
topic cues and exact letter-number cultivar codes within 20 filtered E5 candidates.
Application ranking v3 distinguishes the state abbreviation `UP` from English
“earthing up” and adds climate, manual-weeding and earthing-up cues.
The UI shows the search wording and provides an independent on/off control.
Disable all assistance controls to inspect unassisted E5; research runs are unchanged.

## Run the application

On the configured development machine, from this repository:

```sh
./scripts/start_local_app.sh
```

Open **http://127.0.0.1:8767/** and choose a crop or search all crops. The local
application collection contains **153 passages across five crop groups and four publications**:

| Crop group | Passages |
| --- | ---: |
| Wheat | 20 |
| Barley | 28 |
| Maize (season-specific) | 29 |
| Chickpea / gram | 36 |
| Rapeseed / mustard | 40 |

Sources are PAU's Punjab-specific Rabi 2025–26 publication, ICAR-DMR's maize guide (2011), ICAR's state-specific Rabi 2021–22 advisory, and the Tamil Nadu government's Bengalgram guide excerpt (publication date unknown). Use the publication and source-applicability filters; maize seasons are not interchangeable. The new collection
uses AI-assisted source selection, not invented human approvals. It is separate
from the unchanged 15-passage research pilot and is **not a verified benchmark**.
Source dates, regional restrictions and cultivation conditions remain applicable.

Private source files, the existing pinned E5 model/cache, and
`data/application-language-cards-v2/cards.json` are required for the default launcher; startup
fails if they are missing or changed. A public clone can run the explicitly labeled
synthetic demo after baseline setup using `python -m krishisaarthi.ui.server`.
No restricted source text, translated answer catalogue or weights are distributed in Git.
For evidence-only mode on the configured machine, run `ENABLE_LOCAL_ANSWERS=0 ./scripts/start_local_app.sh`.
Answer cards do not load Qwen or call a paid API. Select Auto-detect or override the
language, enable the source-linked answer checkbox, and inspect the citations.
Unknown wording, missing retrieved support or unsupported conditions yield a
coverage message; this is not proof that the entire corpus lacks information.

See [multi-crop setup and limitations](docs/multicrop-application.md) and the
[submission guide](docs/submission-guide.md). RAG/Direct-LLM experiments remain
separate, with known generation failures and outstanding human assessment.

## Install for the real local demo

Use Python 3.12 (the tested local environment) and Node.js for frontend tests:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dense.lock
python -m pip install --no-deps -e .
./scripts/start_local_app.sh
```

This installs dependencies, not checkpoints or restricted data. The real app additionally needs the existing private `data/application-coverage-v2/final-snapshot/`, original source/canonical files referenced by it, pinned E5 files under `data/models/e5/`, its existing embedding cache and `data/application-language-cards-v2/cards.json`. Do not substitute an unvalidated public dataset or rebuild a research index merely to make startup pass. This repository alone cannot recreate restricted assets; on the configured machine they already exist. Missing assets should produce a blocker, not silent synthetic results.

Open http://127.0.0.1:8767/; use `PORT=8778 ./scripts/start_local_app.sh` if that port is occupied. Keep the terminal open. See [DEMO.md](DEMO.md) for six fixed demonstration questions. No paid API, Qwen download or generation is needed for catalogue summaries. Each real passage shows its original E5 cosine score as **uncalibrated retrieval score, not a probability**. Optional topic ordering can change displayed ranks without changing those scores.

## Report-polish derived analyses

The presentation-ready [report PDF](submission/KrishiSaarthi_Report.pdf), [editable Word report](submission/KrishiSaarthi_Report.docx) and [Markdown report](submission/report.md) are included in the submission package. Private build and audit artifacts remain in `data/submission-report-v4/output/`. The original research reports, signed wheat pilot and expanded dataset are unchanged.

```sh
# Reads saved rankings only: no model inference, retrieval or label changes.
# Output directory must be new and Git-ignored.
.venv/bin/python scripts/analyze_saved_rankings.py --output data/report-derived-new
```

The export `queries.jsonl` has query IDs, language, question text, proposed answerability and target passage IDs, **no source text**. The instructor submission copy is [submission/qa-set.jsonl](submission/qa-set.jsonl), with [provenance and usage notes](submission/README.md). It remains provisional, not verified gold; original annotations and raw research files stay private. `analysis.json`, `answerability.csv` and `standard-metrics.csv` preserve input hashes and definitions. Standard metrics use exact passage IDs on the 300 positive variants; 60 negative variants are excluded. The answerability diagnostic uses all 360 and fits a single threshold per method to maximize accuracy on those same examples, with per-language reporting and no language-specific refit. It is not deployed in the app.

BGE-M3's threshold diagnostic reaches 86.11% accuracy versus the 83.33% always-answerable baseline, with TP=282, FP=32, TN=28, FN=18. Its 91.86% F1 does not imply strong negative detection: 32 of 60 negative questions are accepted. This is same-data development analysis, not held-out performance or calibrated confidence.

## Assignment and evaluation status

See [assignment alignment](docs/assignment-alignment.md) for the PDF requirements,
implemented modules, remaining generation limitations and deliverable locations.
The expanded application evaluation has 360 provisional AI-authored query variants
across 120 nominal needs. Its labels are not verified gold; it is development
material, including questions used for application improvements. Do not describe
reference coverage as answer accuracy or mix it with the frozen wheat benchmark.
Research reports and private annotations remain Git-ignored.

## Submission results and limitations

The versioned local package is `data/submission-final-v1/output/`: paper in Word/PDF,
editable slides, slide PDF, exact saved retrieval metrics and a provenance manifest.
Older packages remain unchanged. The polished report includes the supplied author names and student IDs. Human assessment is explicitly pending; no approvals are fabricated.

| Saved experiment | Actual result | Scope |
| --- | --- | --- |
| Expanded unfiltered retrieval | Complete evidence coverage@5: BM25 56.67%, E5 55.00%, BGE-M3 72.00% | 300 answerable variants; provisional AI labels; identical input text |
| Saved crop-filtered application v2 → v3 | Complete@5 91.33% → 95.00% | In-sample development retest; not the pure baseline configuration |
| Historical Direct vs one-stage RAG | 0 vs 6 answer drafts out of 12 attempts per arm; 4 vs 2 failures | Separate 15-passage wheat development experiment; factual ratings pending |
| Fresh functional reliability check | 12/15 matched proposed behavior (7/10 answer candidates, 5/5 controls) | Frozen fresh functional set; not human-scored factual accuracy |
| Current answer-card smoke checks | 78/78 selected cases produced cited drafts in the intended language | Functional checks used during development; not verified answer accuracy |

The signed wheat pilot (15 passages; 16 groups; 48 variants) is separate from the
153-passage application and its 360 provisional variants. Positive pilot metrics
include 36 variants; expanded positive metrics include 300. Unanswerables are
retained but excluded from positive-evidence retrieval metrics.

General Hindi/Hinglish LLM generation remains unreliable. The answer catalogue
covers 26 topics (wheat 4, barley 6, spring maize 5, chickpea 6, mustard 5), and
supports only recognized intents/conditions. Both source passages are required
for supported two-topic questions. It does not provide a calibrated confidence
score or certify agricultural correctness. The latest wording fixes were not
used to rewrite saved benchmark results.

Saved earlier check totals remain in their dated reports. Current report-polish verification: **741 Python tests and 18 frontend tests passed**. The independent saved-number audit passed 899 checks with no mismatches; 2,484 pre-existing private artifacts retained their hashes. The real launcher and raw-score display were checked on loopback port 8778.
The separate QA scoring module implements EM/token F1 and answerability confusion
counts with explicit failure denominators. Saved generator diagnostics use
provisional AI references; these are not verified final QA accuracy.

## Current implementation

- Text PDF/plain-text ingestion, canonical offsets, hashes and source/page provenance.
- Registry, page audits, reviewed-region selection and deterministic chunking
  (default 256 baseline Unicode tokens, 48-token overlap).
- BM25, multilingual E5-base and dense-only BGE-M3 through one Retriever interface.
- Equal-weight RRF and a separately labeled non-positive-BM25-gated diagnostic.
- Recall, explicitly named cumulative evidence MRR, ALL-span complete evidence
  coverage, per-language metrics and BM25 lexical diagnostics.
- RAG EvidenceSelector, conservative EvidenceSufficiencyChecker, PromptBuilder,
  Generator interface, deterministic mock, CitationValidator and RAGPipeline.
- Optional pinned local MLX adapter with offline checkpoint validation and measured local inference support.

- Local cream-and-green evidence UI with crop filtering and read-only official-source E5 retrieval (Top-K=5)
  and an explicitly selected synthetic fallback; see [launch instructions](docs/retrieval-ui.md).

No model training, general query translation, voice or image analysis is implemented.
The application has optional bounded Hinglish glossary and everyday-word expansion;
these do not alter research baselines. Historical retrieval experiments remain separate from RAG. Public
source code/tests contain synthetic fixtures; research documents, extracted text,
original annotations, weights and experiment outputs remain local under ignored `data/`. Only the explicitly authorized source-text-free QA export and submission report are published.
No synthetic result is a research finding.

## Setup and tests

Python 3.11+; current development environment uses Python 3.12 on Apple Silicon.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .
python -m pytest -q
python -O -m pytest tests/test_runtime_validation.py tests/test_rag.py tests/test_mlx_adapter.py tests/test_page_provenance.py -q
```

For dense runs use `requirements-dense.lock` instead of `requirements.lock`.
Optional MLX/model assets require explicit approval and a separate environment; see docs/rag.md.
All runtime integrity checks use explicit exceptions and remain active under `-O`.
Pytest may warn about ordinary assertions under `-O`; subprocess guard tests verify
actual exceptions independently of test assertions. The full normal-mode suite is
still required.

## Synthetic ingestion and retrieval

Run commands from the repository root, using fresh local output paths:

```sh
python -m krishisaarthi.cli --config configs/baseline.toml ingest --manifest tests/fixtures/manifest.jsonl --output-dir data/demo-new
python -m krishisaarthi.cli --config configs/baseline.toml chunk --documents data/demo-new/documents.jsonl --output data/demo-new/passages.jsonl
python -m krishisaarthi.cli search --passages data/demo-new/passages.jsonl --query 'wheat' --k 3
python scripts/demo_rag.py
```

The last command uses a clearly synthetic review and mock generator; it returns a
`review_required` draft, never a factually certified answer or real human approval.

## Existing local corpus and experiments

```sh
python -m krishisaarthi.corpus --help
python scripts/run_dense_pilot.py --model e5 --output data/experiments/e5-pilot-v0.1-run-002
python scripts/run_dense_pilot.py --model bge-m3 --output data/experiments/bge-m3-pilot-v0.1-run-002
python scripts/run_hybrid_pilot.py --constant 60 --output data/experiments/hybrid-comparison-v0.1-run-002
```

Dense commands require the approved pinned checkpoints and validated frozen local
corpus/signed export. Run one model at a time. Hybrid replays full validated saved
baseline rankings. These commands never re-export annotations or change prior runs.
They are not runnable from public Git alone without authorized local artifacts.

## Conservative RAG CLI

```sh
python -m krishisaarthi.rag --documents data/pilot-v0.1/documents.jsonl --passages data/pilot-v0.1/passages.jsonl --question 'What source evidence is available about wheat soil suitability?' --evidence-only
python -m krishisaarthi.rag --documents data/pilot-v0.1/documents.jsonl --passages data/pilot-v0.1/passages.jsonl --question 'What source evidence is available about wheat soil suitability?' --generator mock
```

Without a new question-specific sufficiency review, the second command correctly
returns `insufficient_evidence` and does not call the generator. No gold labels or
annotation-derived answerability are consulted. An actual human may review the
first command's evidence pack and fill the separate support-review schema, then
pass `--review data/<new-review>.json`. This is not the research annotation sign-off
form, and the existing signed evaluation dataset must not be converted into it.

For explicitly controlled generation research, add `--mode research_draft`.
This mode attempts candidate generation from validated nonempty retrieved evidence
without inventing a sufficiency review. It keeps answerability unestablished and
returns drafts as `review_required`; abstentions and invalid outputs remain explicit.
The default `conservative` behavior is unchanged. Never use this mode as verified
agricultural advice. It does not consult gold labels.

Structural citation validation checks IDs, offsets and quoted source bytes. It
**does not prove factual entailment**. Every generated claim remains an unverified
draft requiring review, even after evidence has been judged sufficient to attempt.

## Architecture and documentation

`ingestion/` → `preprocessing/` → `retrieval/`; `evaluation/` independently scores
retrieved evidence. `corpus/` manages local provenance and admission. `rag/` composes
retrieval and generation without importing gold schemas or reading annotations.
Source-byte corpus validation is reused from the evaluation validation utility.

- [Corpus preparation and historical review workflow](docs/corpus-preparation.md)
- [Dense setup, revisions and reproduction](docs/dense-baselines.md)
- [RRF definitions and reproduction](docs/rrf-baselines.txt)
- [RAG contracts, manual sufficiency gate and optional MLX](docs/rag.md)

Recall counts covered gold spans once; cumulative evidence MRR finds the earliest
prefix covering any gold span; complete coverage requires all spans. Conventional
passage-level `mrr_at_k` is reserved for manually judged passage relevance.
Explicitly unanswerable queries remain in datasets but are excluded from positive
retrieval metrics. No score threshold constitutes a universal answerability test.

## Research integrity and limitations

The 15-passage single-document pilot is exploratory. Source matching and human
annotation sign-off do not certify independent agricultural correctness or current
recommendation validity. Preserve geographic, temporal, cultivation and numeric
conditions. Do not infer chemical recommendations or diagnosis from missing evidence.

Raw/restricted artifacts must not be force-added to Git. No commit/push is automatic.
The checkpoint includes source, configurations, dependency pins and synthetic tests;
new questions require genuine review before export or labeled evaluation.

## Parameterized approved-corpus benchmark

See [parameterized benchmark](docs/parameterized-benchmark.md) for configuration,
strict approved-snapshot loading, evidence-family split validation and separate
group-macro complete-evidence reporting. Original pilot runners and results remain unchanged.
