# Fifteen difficult cases: retrieval and generation error analysis

Prepared 30 November 2026 from existing saved artifacts. **AI-assisted qualitative
analysis, pending human review.** This is a purposively selected case series, not
a random sample, new benchmark, accuracy estimate or independent human evaluation.
No source excerpts, raw model outputs, signed query text or reference answers are
reproduced in this shareable document. Exact questions, raw outputs, evidence and
provenance are available only in the private companion materials.

## Two separate evidence sets

**Cases D01–D09: frozen wheat QA development experiment.** Four original information
needs (IN06, IN07, IN10, IN14), each in English, Hindi and Hinglish, produced 12
paired inputs and 24 real calls: 12 Direct and 12 one-stage RAG. This case series
selects nine language-specific pairs from those twelve; language variants are not
independent information needs. Both arms used the same pinned Qwen checkpoint,
384-token cap, temperature/seed configuration, one call, no retries or repairs.
RAG used saved E5 Top-5 evidence from the 15-passage PAU wheat pilot. Direct received
no evidence. Prompt length and latency differed; Direct ran first. No aggregate
comparison with the application corpus is valid. Original execution metadata is
in `docs/qa-c3-execution.txt` and the private run manifest.

**Cases D10–D15: application development checks.** These are six selected variants
from a separate 30-query/60-search check of the 153-passage, four-publication,
five-crop collection. Existing glossary and everyday-word assistance were ON in
both arms; topic ranking was toggled. Source/region selectors were set to all and
crop was selected. The ranking fixes were developed using these questions, so the
retest is explicitly in-sample. No gold labels, research metrics or held-out
improvement claims follow from it.

## Case analysis

| ID / saved case | Difficulty | Observed behavior | Interpretation and lesson |
| --- | --- | --- | --- |
| D01 / IN06 English | Symptom comparison; fluent unsupported explanation | Direct failed the claim-object schema and added a nutrient-mobility explanation not established by the corpus. RAG produced a structured comparison tied to E1, preserving younger versus lower leaves. | Formatting validity and factual support are separate axes. The RAG comparison is a candidate supported response, not independently certified agricultural advice. Failed Direct text remains a failure even where part resembles the evidence. |
| D02 / IN06 Hindi | Cross-language evidence use and false absence | RAG retrieved the relevant comparison as E1 but withheld, saying the necessary leaf details were absent. Its explanation was English. Direct exhausted the output limit. | Relevant retrieval is insufficient for successful QA: the generator can overlook explicit evidence. Review withholding explanations and requested-language adherence, not just status. |
| D03 / IN06 Hinglish | Fine-grained qualifier reversal; unsolicited action | RAG cited E1 but reversed a leaf-tip qualification and appended a fertilizer action beyond the symptom question, omitting an exception. The claims were English. | A valid citation can accompany an unsupported detail. Claim-level review must check exceptions and additions, not merely topic alignment or citation IDs. |
| D04 / IN07 English | Local agricultural term and numerical mapping | Direct withheld and speculated that the local plot term referred to water-volume units. RAG used E1 to preserve the distinct heavy/light soil plot counts. | Named/local terminology can trigger confident explanatory mistakes even during withholding. Distinguish plot count from volume and assess the source-specific mapping. |
| D05 / IN07 Hindi | Correct-looking partial content inside a failed response | E2 supplied both counts; the RAG raw output contained the corresponding mapping but ended before completing JSON. Recorded outcome: output-length exhaustion. | Do not salvage partial text into a successful answer or abstention. Keep the failure in the attempted-call denominator and separately note that retrieval supplied the evidence. |
| D06 / IN10 English | Two-source disease comparison | Direct failed schema validation and added disease details inconsistent with or unsupported by the corpus. RAG cited E1 and E2 separately and preserved grain-versus-ear distinctions. | A multipart comparison requires both descriptions. The RAG draft is a candidate supported comparison; source descriptions do not establish diagnosis or treatment. |
| D07 / IN10 Hindi | Generation repetition despite complete retrieval | Both disease descriptions were in Top-5 (E1 and E3), but the RAG output entered repetition during the first claim. | This is a generation failure, not a failure to retrieve both passages. Repetition stops should remain explicit failures rather than be reported as abstention. |
| D08 / IN10 Hinglish | Wrong-crop drift and semantically damaged code-mixing | Direct's failed-schema text changed the crop. RAG had valid E1/E2 citations, but malformed grain/ear and rachis wording made the comparison unreliable. | Structural citations and readable English reasoning do not repair corrupted answer claims. Human bilingual semantic review is needed. |
| D09 / IN14 English | Missing numeric threshold; corpus-relative absence | Both arms withheld. RAG limited its missing-cutoff explanation to supplied evidence; Direct made broader claims about absence of standards. Inspection of all 15 frozen passages found no requested cutoff. | Appropriate withholding action does not validate every statement in its explanation. Corpus absence must not become a claim of worldwide absence or externally verified falsity. |
| D10 / application group 3 English | Everyday spacing wording versus similar vocabulary | Original ON and OFF Top-5 missed the spacing passage; a two-rowed variety was first. Revised ON moved the previously identified spacing passage to rank 1; OFF stayed unchanged. | “Rows” in a variety description is not spacing evidence. Add general wording recognition and inspect body text; this development correction does not prove robustness to unseen paraphrases. |
| D11 / application group 4 Hinglish | Regional comparison and incidental topic mentions | Original OFF missed the comparison; original ON placed it third behind seed-rate/rotation material mentioning irrigated conditions. Revised ON placed the actual regional comparison first. | Incidental cultivation labels should not outweigh irrigation instructions. Regional wording remains a limited dictionary, not complete translation. |
| D12 / application group 5 Hinglish | Romanized inflection in a seasonal timing query | The original glossary left a feminine sowing form unresolved and the topic detector found no sowing cue. Relevant spring planting evidence stayed fifth. Revised ON ranked it first. | Morphological/spelling coverage matters. Retain the spring qualifier; a variety's maturity duration is not a planting window. The exact wording was used during development. |
| D13 / application group 1 Hindi | Dates with geographic and disease-area exceptions | Earlier topic ranking put Punjab sowing evidence first but Haryana/Delhi dates second. Revised ON removed the explicitly incompatible jurisdiction while retaining the Punjab passage and its attached conditional October warning. | Date similarity is not geographic applicability. Preserve variety/area exceptions and source dates; never blend calendars from different jurisdictions. |
| D14 / application group 8 Hindi | Multipart quantity comparison across jurisdictions | UP evidence stayed first, but earlier ON promoted Tamil Nadu spacing lower down. Revised ON removed explicit other-region material and returned three candidates. | Fewer compatible results are preferable to padding with conflicting regions. The source supplies differentiated seed rates and one shared row-spacing statement, not an invented pair of spacing values. |
| D15 / application group 9 Hindi | Sole crop versus nursery, transplanting and intercropping | The relevant sole-crop comparison stayed first, while earlier ON promoted intercropping at rank 2. Revised ON excluded the identified incompatible cultivation contexts. | Shared crop names and units do not make recommendations interchangeable. Topic ranking must retain production-system conditions and subtype exceptions. |

## Direct versus one-stage RAG: what can be reported now

These counts are recomputed from the saved outputs, not new model calls.

| Recorded outcome | Direct / 12 attempts | RAG / 12 attempts |
| --- | ---: | ---: |
| Structurally valid output | 8 | 10 |
| Answer drafts | 0 | 6 |
| Withholding (`uncertain` or `insufficient`) | 8 | 4 |
| Generation/output-contract failures | 4 | 2 |

Direct failures: three schema failures and one output-limit exhaustion. RAG
failures: one output-limit exhaustion and one repetition stop. Twelve claim-to-source
references in the six RAG drafts resolved structurally. This does not mean twelve
factually supported claims. Direct supplied-evidence citation scoring is N/A.

| Language / four attempts per arm | Direct draft / withholding / failure | RAG draft / withholding / failure |
| --- | --- | --- |
| English | 0 / 2 / 2 | 3 / 1 / 0 |
| Hindi | 0 / 3 / 1 | 0 / 2 / 2 |
| Hinglish | 0 / 3 / 1 | 3 / 1 / 0 |

Human correctness, completeness, faithfulness and language scores remain pending.
No EM, token F1, binary confusion matrix or claim of RAG superiority is derived
from these structural counts. In particular, the Hindi RAG arm produced no valid
answer drafts, and two nominal Hinglish RAG drafts used English claims.

## Traceability and review

Private source records (never commit or publicly redistribute):

- QA run: `data/qa-c3-real-development-v1/results.json`, keyed by full case ID
  `pilot-v01-in-NN-LANGUAGE` and `arm`; `handoff.json` preserves saved E5 evidence.
- Original human review: `data/qa-c4-human-review-v1/package.json`, `pairs` keyed
  by case ID, with E-handles and exact passage/document/span provenance.
- New AI-assisted review of all 24 outputs:
  `data/submission-analysis-v1/qa-output-review.html` and `.json`.
- Application before/after records: `data/ranking-30-review-v1/results.json`
  and `data/ranking-30-retest-v2/final/results.json`, keyed by `group`,
  `payload.language`, and `payload.rank_assistance`. These are a separate corpus.
- Machine-readable 15-case bindings and fingerprints:
  `data/submission-analysis-v1/case-index.json`.

Start the existing human-review form with the command in
`docs/qa-c4-human-review.txt`. Inspect the original raw output and evidence before
reading the AI-assisted assessment where possible, to reduce anchoring. Enter
only your own reviewer identifier and judgments. Review all 24 outputs, including
withholding explanations and failed raw outputs. Export decisions through the
existing form; partial exports are permitted. Do not turn these assistant notes
into completed human checkboxes or approved reference answers.

## Limits and follow-up

The case selection intentionally exposes failures and illustrative successes; it
cannot estimate prevalence. Multiple cases share the same information need.
The application retest is in-sample and must remain separate from the frozen wheat
experiment. There was no external agricultural correctness check, new PDF visual
inspection, new model execution, or reference-answer approval during this analysis.

The immediate next step is genuine human response review. After that, summarize
approved ratings with failures and uncertainty explicitly accounted for, and
incorporate this case analysis into the paper and presentation. Do not silently
replace the original cumulative-evidence metric with conventional passage MRR.
