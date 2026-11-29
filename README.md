# KrishiSaarthi

A local multilingual agricultural **evidence finder** for English, Hindi and
Hinglish questions. The application uses pinned multilingual E5 and displays
source passages with document/page citations. It does not generate answers.
Optional application-only topic ranking recognizes English, Hindi and Hinglish
topic cues and prioritizes matching passage bodies within 20 filtered E5 candidates.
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

Private source files and the existing pinned model/cache are required; startup
fails if they are missing or changed. A public clone can run the explicitly labeled
synthetic demo after baseline setup using `python -m krishisaarthi.ui.server`.
No restricted source text or weights are distributed in Git.

See [multi-crop setup and limitations](docs/multicrop-application.md) and the
[submission guide](docs/submission-guide.md). RAG/Direct-LLM experiments remain
separate, with known generation failures and outstanding human assessment.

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
annotations, weights and experiment outputs remain local under ignored `data/`.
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
