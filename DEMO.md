# KrishiSaarthi: six-query local demonstration

Run from the repository root:

```sh
scripts/start_local_app.sh
```

Open **http://127.0.0.1:8767/** and leave that terminal running. The launcher uses the existing private 153-passage collection, pinned E5 cache and multilingual source-linked cards. It does not download a model or run Qwen. A fresh public checkout alone lacks these private assets. If the port is already occupied, use `PORT=8778 scripts/start_local_app.sh` and open that port instead; do not kill an unknown process.

Select the real local collection, the crop and language shown below, and enable source-linked answers, glossary, everyday wording and topic ranking. Keep source and region selectors at All for these exact checks. Explain that each response is a bounded source-linked draft, not an independently verified agricultural recommendation. Click its citation to show the actual document, PDF page, date and applicability. The sources are English; the summary can be Hindi or Hinglish.

| Order | Crop / language | Exact question | Expected behavior |
| --- | --- | --- | --- |
| 1 | Barley / English | Please explain the watering requirements for barley. | Source-linked barley irrigation draft (`barley-irrigation`); retain regional conditions. |
| 2 | Chickpea / English | Could you tell me what soil suits chickpeas? | Source-linked soil suitability draft (`chickpea-soil`), with exclusions and citation. |
| 3 | Wheat / Hindi | गेहूँ की फसल की कटाई किस समय करनी चाहिए? | Hindi harvest-readiness draft (`wheat-harvest`); do not present readiness as a universal calendar date. |
| 4 | Spring maize / Hindi | वसंतकालीन मक्का में मिट्टी चढ़ाने का समय बताइए। | Hindi earthing-up draft (`maize-earthing`), keeping spring-maize applicability. |
| 5 | Rapeseed–mustard / Hinglish | Sarson ke liye kis type ki mitti suitable hoti hai? | Hinglish soil draft (`mustard-soil`) with source restrictions and citation. |
| 6 | Wheat / Hinglish | Aaj Ludhiana mein gehu ka mandi price kya hai? | Explicit insufficient-evidence/live-price-unavailable response; no invented price or cited cultivation passage presented as a price answer. |

For the first five, the API should return `review_required`, `candidate_supported`, the named card, and source-bound citations. The sixth should return `insufficient_evidence`, `not_established`, and restriction `live_prices`. All six should record `generator_called: false`. These are functional expectations, not gold labels or measured factual accuracy. If a request behaves differently, show the coverage message honestly; do not edit questions or rankings to conceal failures.

## Readiness check — 30 November 2026

- Full Python suite: **732 passed**, including five new synthetic review-sheet tests. The earlier saved experimental report still records its original 727; no historical result was replaced.
- Frontend suite: **17 passed** (`node --test tests/ui.test.cjs`).
- `PORT=8778 scripts/start_local_app.sh` successfully launched the real service on loopback; `/api/status` responded.
- All six fixed requests above returned the expected statuses and card IDs (five drafts, one live-price refusal), with requested-language fields and zero generator calls. Citation bindings were checked against the evidence actually returned. This is a demo smoke check, not a rerun of a research experiment or a human factual review.
- Startup emitted a Transformers `torch_dtype` deprecation warning; it did not prevent loading. Existing local dependencies and weights are required.
- Protected records were hash-checked separately; see the private report audit. No retrieval tuning, new models, evaluation labels or review decisions were created.

Private startup/response/test logs: `data/submission-report-v3/`. Do not commit this directory or share raw source passages. The temporary verification server is stopped after checking; the normal launcher command remains the way to start the demo.

## Blank review sheet

```sh
.venv/bin/python scripts/prepare_review_sample.py \
  --output data/submission-report-v3/review/review-60.csv
```

The already-prepared file has 60 variants: four per crop/language pair, comprising three proposed answerable and one proposed unanswerable information need per crop, each in all three languages. It is selected by deterministic seed 42, independent of retrieval success. All candidate evidence spans are supplied, including multipart spans; negative controls have an empty evidence cell. Both reviewer fields are blank. The script refuses to overwrite an existing sheet; use a new ignored output filename to reproduce it.

A reviewer should inspect question meaning, source conditions and every required span, then enter their own verdict and explanation. A blank negative-control evidence cell is not proof of corpus absence: review the full relevant collection. This sheet does not replace the original sign-off workflow, and it does not produce verified gold labels.

## Report-polish follow-up — 30 November 2026

The subsequent full suite passed **741 Python tests and 18 frontend tests**. The existing launcher successfully served the real collection on temporary loopback port 8778. A browser search for “What soil suits barley?” displayed five original E5 cosine scores with the exact label “uncalibrated retrieval score, not a probability”. This checked score transport and display, not retrieval accuracy. The earlier six-query checks above remain separately recorded. No generator was called. The new threshold diagnostic is offline only and is not used by the app.
