# Submission and demonstration guide

## Project scope

KrishiSaarthi retrieves English crop evidence for English, Hindi and Hinglish
questions. Its primary application uses pinned multilingual E5 and shows the top
five passages with document/page references and canonical offsets. These are
retrieval results, not verified agricultural recommendations. Optional answer cards
provide source-linked multilingual summaries for 26 topics; they are not general
LLM generation, and their translations remain pending human review.

The working application contains 153 passages across wheat (20), barley (28),
season-specific maize (29), chickpea (36) and rapeseed–mustard (40), drawn from
four official publications. Expanded source selection is AI-assisted, not newly
human-verified research evidence. Dates, regions and cultivation conditions must
remain attached to every passage.

A separate expanded development dataset contains 120 nominal information needs
and 360 language variants. Its 100 proposed answerable groups contribute 300
scored variants; 20 negative-control groups contribute 60 excluded variants.
The negatives reuse four templates across crops. All labels are provisional
AI judgments, and no held-out claim is supported. See
[assignment alignment](assignment-alignment.md) for honest completion status.

## Run the existing local application

From the repository root on the configured development machine:

```sh
./scripts/start_local_app.sh
```

Open http://127.0.0.1:8767. Stop with Ctrl-C. If that address is already serving
the app, use the running server. Startup validates frozen source provenance, the
pinned local E5 checkpoint and the existing passage embedding cache. Missing or
changed artifacts cause an error; the application does not silently download,
rebuild or switch models. The launcher explicitly selects the application snapshot. The original pilot
remains available through the original `--real` command without `--collection`.

A public checkout has code and synthetic fixtures, not the copyrighted corpus or
model weights. For a reproducible synthetic demonstration, install the baseline
dependencies as described in README, then run without `--real`:

```sh
PYTHONPATH=src python -m krishisaarthi.ui.server --port 8766
```

Choose **Synthetic demo fallback** explicitly. This verifies the interaction, not
the quality of real multilingual retrieval. Keep this distinction in the demo.

## Five-minute demonstration

1. Show that the real local E5 collection is available.
2. Select Chickpea and enable source-linked answers. Try “When should I sow chickpea?”,
   “चना कब बोना चाहिए?” and “chana kab ugaana chahiye” with automatic language detection.
   These are demonstration prompts, not new labeled evaluation records.
3. Expand citation details: passage ID, source document, physical page and offsets.
   Explain that original English source text is retained alongside an AI-prepared summary in the requested language.
4. Inspect whether the passages actually address both parts of the question; Top-5
   retrieval is not a guarantee of complete evidence or answerability.
5. Show the explicit synthetic fallback and error/empty-input behavior separately.

Do not describe similarity rankings as confidence in agricultural correctness.
Do not open or distribute raw local source documents as part of a public bundle.

## Architecture to explain

PDF/text ingestion preserves canonical text and provenance. The corpus workflow
admits human-reviewed regions and applies deterministic 256-token chunking with
48-token overlap. A Retriever interface supports BM25, E5, BGE-M3 and RRF. The app
uses existing E5 embeddings and encodes only the new question. The local Python
HTTP server passes trusted evidence metadata to the existing browser UI.

Evaluation is separate from live inference. Signed pilot queries and labels do
not enter the live retriever or model prompts. Recall measures covered evidence
spans; cumulative evidence MRR measures the first rank prefix covering any span;
complete evidence coverage requires all spans. Explicitly unanswerable queries
are excluded from positive-evidence metrics and counted separately.

## Dataset and experiment claims

| Material | Status and proper use |
| --- | --- |
| Application Coverage v2 | 153 passages, five crop groups, four sources; AI-assisted local collection |
| Expanded development evaluation | 360 AI-authored variants, provisional evidence labels, no independent held-out claim |
| PAU Pilot v0.1 | 15 approved passages; frozen research corpus preserved |
| Original retrieval evaluation | 16 information needs, 48 signed language variants; exploratory pilot only |
| Other collected wheat documents | Review candidates or HOLD material; not automatically admitted |
| Code-mixing variants | Pending review; do not describe as a verified independent test set |
| Direct-versus-RAG outputs | Separate experimental outputs; human assessment remains incomplete |
| Synthetic fixtures | Engineering tests only, never research performance evidence |

Known Qwen failures include invalid structured output, unsupported claims and
unreliable supported Hindi/Hinglish answers. Citation structure alone cannot
establish factual support. Keep generation out of the main evidence-search demo.

## Status and remaining work

The multi-crop application and source-bound E5 cache are implemented. It uses the
same 256-token/48-overlap chunking settings with explicit source-section boundaries.
The frozen research pilot, labels, HOLD decisions and prior results are unchanged.

The expanded collection is an application dataset, not an automatically approved
research corpus. Human assessment remains optional follow-up for the assignment
but necessary before claiming human-verified evidence or answer quality. A separate provisional AI-label evaluation has been run on the expanded collection.
Existing pilot scores do not describe its performance. UI visual polish can follow independently.

See `docs/multicrop-application.md` for snapshot verification, the explicit launch
command, cache reproduction and limitations. Do not publish local source text.

## Tests and handover

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q
node --test tests/ui.test.cjs
```

The HTTP tests require localhost socket access. `tests/qa_review.test.cjs` also
requires Playwright resolvable by Node and the installed Chrome path declared in
that file. It tests synthetic review data, not the real model. Do not download new
models or browsers simply to run the submission demo.

Keep `data/`, model weights, embeddings, annotations and experiment outputs out of
Git. Share source, dependency lockfiles, tests and documentation. Provide research
artifacts only through separately authorized local access. Human assessment may
remain deferred, but its incompleteness must remain explicit in the report.

## Current submission package

Use `data/submission-final-v1/output/` rather than older paper drafts. It contains
`paper.docx`, `paper.pdf`, `presentation.pptx`, `presentation.pdf`,
`retrieval-results.csv`, `provenance.json` and a package checklist.
The files remain private and Git-ignored. Do not distribute the corpus, model
weights, translations or raw experiment outputs in a public repository.

Fill in the student name, ID and affiliation before submission. The paper reports
measured limitations rather than declaring all assignment requirements complete:
general multilingual generated QA, calibrated answer confidence and human factual
review remain open. Functional answer-card checks do not establish factual accuracy.
No new model runs or research evaluations were performed to prepare this package.
