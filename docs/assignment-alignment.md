# CSET 346 assignment alignment

This checklist follows the supplied `PJ_09 (2).pdf`, sections 2–11. It records
implementation status, not instructor acceptance. Last updated 30 November 2026.

## Required modules and evidence

| Requirement | Implemented evidence | Status and limitation |
| --- | --- | --- |
| Document processing and provenance | `ingestion/`, `corpus/`, deterministic 256/48 chunking, source hashes and offsets | Implemented; restricted originals and text remain private |
| Module 1: lexical versus dense | BM25, pinned multilingual E5, dense-only BGE-M3 | Implemented; expanded seven-way baseline uses identical text/queries and full collection |
| Module 2: three language types | English, Hindi, Hinglish queries; per-language reports | Implemented; expanded language equivalence is AI-assessed, not human signed |
| Module 3: hybrid comparison | Equal-weight RRF k=60 and separate zero-score gate | Implemented; no novelty or universal superiority claim |
| Module 4: Direct LLM versus RAG | Existing pinned Qwen/MLX, equal one-call arms, 24 saved calls | Implemented on a separate small development set; not rerun on all 360 variants |
| Module 5: unanswerability/hallucination | Explicit negative controls, conservative RAG, saved abstention/failure outputs | Partial: domain notices and structural failure handling are not calibrated general answerability; human factual assessment deferred |
| Module 6: 15 difficult cases | `docs/difficult-cases-analysis.md` and protected detailed review | Completed AI-assisted analysis; not human correctness ratings |
| Evidence-grounded answer generation | RAG interfaces, application-managed citations, pinned local generator | Implemented experimentally but not reliably successful for supported Hindi/Hinglish answers; main real app offers retrieval plus 26 bounded multilingual answer topics, with translations pending review |
| Recommended 300–500 QA instances | 120 nominal needs × 3 languages = 360 variants with candidate source references | Numerical target reached as draft material; 120 needs, not 360 independent samples; not 360 verified concise answer references |

The 360-query set has 100 proposed answerable groups and 20 deliberately
unanswerable groups. Positive-evidence metrics score 300 variants. Twenty negative
groups reuse four controls across crops, so negative difficulty/diversity is limited.
Twenty-four answerable needs require multiple source intervals. Exact references
use whole frozen passages; alternative valid evidence is not exhaustively judged.

## Metrics and claims

Existing metrics retain their definitions: strict span Recall@1/3/5,
`cumulative_evidence_mrr_at_k` (first completed ANY span), and
`complete_evidence_coverage_at_k` (ALL required spans). Cumulative evidence MRR is
not conventional passage-level MRR. No conventional passage MRR, factual accuracy or hallucination rate is fabricated.
Separate EM/token F1 and answerability diagnostics now exist for a nine-case-per-model
local generator check, explicitly marked AI-provisional; these are not final human QA scores.

Expanded app retests use provided crop filters and metadata-enriched E5 vectors.
The pure seven-way baseline has no crop filter, no assistance and exact passage
text. These are different experimental conditions: compare app OFF/ON/v3 within
the app block, not as a model-only contest against plain E5. Ranking v3 was developed
after observing the development failures. Keep all gains explicitly in-sample.
No questions, labels, target intervals, denominators or source files were changed
to improve a reported score. All previous results remain preserved.

## Deliverables and private locations

| Deliverable | Location / state |
| --- | --- |
| Source, setup and tests | README, requirements lockfiles, src, tests; 708 Python and 17 frontend checks passed; changes not automatically committed |
| Working demonstration | `./scripts/start_local_app.sh`, localhost port 8767; actual evidence with source/page citations |
| Dataset description and questions | `data/expanded-evaluation-v1/dataset.json`, `review.html`, source-bound manifest |
| Expanded baseline metrics and rankings | `data/expanded-evaluation-v1/runs/`, `metrics.csv`, `report.html` |
| Ranking improvement and assignment report | `data/assignment-improvement-v1/` |
| Updated paper and presentation | `data/submission-final-v1/output/paper.docx`, `paper.pdf`, `presentation.pptx`, `presentation.pdf` (10 slides); current package with author fields pending |
| Original paper draft | `data/submission-paper-v1/`; retained as historical draft, not the latest primary result |
| Direct/RAG raw outputs | `data/qa-c3-real-development-v1/`; immutable, not rerun in this milestone |
| Human scoring | Deferred; no identities, timestamps or approvals fabricated |

## What is still incomplete

The PDF requires generated answers and unsupported-question handling, not only
search results. The current real-data UI is therefore a strong retrieval demo but
not a fully reliable realization of that whole requirement. The synthetic QA
endpoint is a finite test double and must never be presented as real RAG.

Remaining work: reliable multilingual generated answers, representative calibrated
answerability evaluation, reviewed answer correctness/faithfulness, and independent
question/evidence-family evaluation. Author name, student ID and affiliation must
be filled in by the student; academic verification cannot be automated or invented.
The assignment's confidence score is an ideal output, not permission to relabel
cosine similarity as answer correctness probability.

## Reproduction and safety

Run `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q`
and `node --test tests/ui.test.cjs`. HTTP tests need localhost socket permission.
The existing local model and source caches are required for real runs. Do not
silently download, rebuild or substitute another source/model. Private experiment
scripts reject existing output files; use a fresh, explicitly versioned private
run directory for further experiments. Keep all `data/` artifacts out of Git.

## Current answer mode

The free local application now serves source-linked summaries for 26 topics across
five crops in English, Hindi and Hinglish. It supports controlled paraphrases,
requires every selected source to be retrieved and validated, and refuses unknown
conditions rather than inferring them. All 78 selected language/topic checks
produced cited drafts in the intended language, after development fixes. This is
a functional result, not factual verification or general RAG performance.
Historical evaluation runs and the signed pilot are unchanged.
