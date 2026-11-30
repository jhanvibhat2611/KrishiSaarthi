KrishiSaarthi Multilingual Agricultural Evidence Retrieval and Controlled QA

Jhanvi Bhat (S24CSEU0687) · Nishika Upadhyay (S24CSEU0606)
Shruti Maheshwari (S24CSEU0528) · Supriya Sharma (S24CSEU0571)
CSET 346 Natural Language Processing
30 November 2026
Mentor: Dr. Ankur Kumar Singh

Abstract—On the unfiltered comparison, BGE-M3 achieves 72.00% complete evidence coverage@5, versus BM25’s 56.67% and multilingual E5’s 55.00%. KrishiSaarthi searches 153 passages from four official publications across five crop groups. Its 120 information needs have 360 English, Hindi and Hinglish variants; positive retrieval metrics include 300 answerable variants and exclude 60 negatives. Complete coverage requires all designated evidence spans. Separate crop-filtered application corrections raise coverage@5 from 91.33% to 95.00% on development data, not out of sample. A BGE-M3 top-score threshold fitted and tested on the same data reaches 86.11% answerability accuracy and 91.86% F1, versus the always-answerable baseline’s 83.33% accuracy and 90.91% F1; it rejects only 28 of 60 negatives. In a separate Direct-versus-RAG experiment, 12 calls per arm produce zero versus six draft answers; Hindi produces no valid RAG drafts. The working app therefore uses bounded source-linked multilingual summaries. Retrieval coverage and valid citation structure do not establish factual correctness, and the detector is not calibrated answer confidence.

Index Terms—Multilingual retrieval, Hindi, Hinglish, BM25, dense embeddings, reciprocal rank fusion, evidence-grounded QA.

## I. Problem and implementation

The assignment asks whether multilingual retrieval and RAG improve evidence-grounded cross-lingual QA. The system therefore keeps ingestion, preprocessing, retrieval, generation, verification and evaluation separate. Source files, immutable canonical text, physical pages, exact offsets, document hashes and stable passage IDs are preserved. Deterministic chunking uses 256 Unicode-aware baseline tokens with 48-token overlap and source-region boundaries. Model-specific token limits are checked without silent truncation.

Because local generation was unreliable for Hindi/Hinglish, the app returns source-linked catalogue summaries and an explicitly uncalibrated retrieval score rather than unrestricted generated answers or calibrated confidence.

The local application binds to 127.0.0.1 and uses the existing pinned E5 collection. It detects English, Hindi and Hinglish with a user override, filters crop and source applicability, and displays trusted passage citations. Optional application-only glossary and topic assistance remain separate from the historical research runs. The current answer feature is a deterministic catalogue of 26 source-linked summaries, each available in three languages. A controlled intent grammar supports common paraphrases; unfamiliar conditions, negation, regions and unmatched topics are not silently discarded. Every required answer card must have its exact supporting passage among the retrieved results. Source hashes and canonical spans are validated before a summary is displayed. Unmatched requests receive a coverage message, not a claim that the entire corpus lacks the answer. This bounded mode does not use general LLM generation.

### Implementation tools

We use Python for ingestion, validation, retrieval and evaluation; a lightweight standard-library HTTP server exposes the local application. The browser uses HTML, CSS and vanilla JavaScript with Fetch, not a separate frontend framework. pypdf extracts text; regex supplies Unicode-aware tokenization; Pydantic validates schemas; SHA-256 fingerprints bind source files, canonical text, selected spans and experiment configurations. JSON/JSONL stores records, and local vector caches avoid repeated passage encoding. There is no external vector database or paid API in the working application.

rank-bm25 0.2.2 implements the lexical baseline. Dense inference uses PyTorch 2.8.0, Transformers 4.57.1, SentencePiece 0.2.1, tokenizers 0.22.1, safetensors 0.6.2 and huggingface-hub 0.36.0. The experimental Apple Silicon generator uses MLX 0.26.5 and mlx-lm 0.26.3. NumPy supports vector operations. pytest and Node’s test runner exercise backend and UI behavior. Git/GitHub version code; dependency lockfiles pin environments. Word/PDF and slide artifacts are separate submission outputs. No fine-tuning, voice input or image diagnosis is implemented.

### Processing and inference flow

Offline: official PDF → immutable extraction → page-quality audit → selected contiguous source regions → deterministic passages → validated local embeddings. Online: question and crop/language selection → optional visible wording assistance → E5 retrieval → optional application topic/applicability ordering → Top-5 passages → exact source-bound answer-card matching or coverage message. Citations expose document/page and canonical-span identity. The experimental RAG branch instead builds a prompt from retrieved E-handles, invokes Qwen and validates its output. This branch is evaluated separately from the deterministic answer mode.

## II. Data and annotation status

The collection has wheat 20, barley 28, season-specific maize 29, chickpea 36 and rapeseed–mustard 40 passages. Sources are PAU Punjab Rabi 2025–26, ICAR-DMR maize guidance (2011), the state-specific ICAR Rabi 2021–22 advisory and a Tamil Nadu Bengalgram guide of unverified publication date. Unknown reuse permissions remain unknown; originals and extracted text stay private. Region, crop subtype, season and cultivation conditions must not be blended.

Each crop contributes 24 nominal information needs and 72 language variants. There are 100 proposed answerable needs and 20 negative controls, expressed in three languages. The negatives reuse four families: live prices, next-day field weather, a private field laboratory measurement and exact future yield. These are easy boundary controls. They do not establish representative abstention performance. Twenty-four answerable needs require multiple spans; 122 distinct passages are designated as targets.

Data and label status. The expanded questions, language variants, candidate evidence mappings, reference summaries and qualitative assessments are AI-authored and provisional; human review is pending. No reviewer identities, verification or signoffs are invented. The 300–500-instance recommendation is met numerically by 360 variants, not independent verified QA pairs. Languages share information needs; full-passage candidate references may omit alternative valid evidence, and some questions were exposed during development. The four negative templates are narrow boundary controls. These materials are development/stress data, not an independent held-out test. The original signed pilot retains its separate status. A balanced 60-variant review sheet is prepared with blank verdict and notes fields.

The original controlled wheat pilot remains a separate frozen corpus of 15 PAU passages. Its signed evaluation has 16 information needs and 48 variants: 12 answerable groups (36 variants) and four corpus-relative unanswerable groups (12 variants). IN-08 and IN-10 require ALL designated evidence spans. The expanded application is a separate collection and benchmark.

The application source documents are cited in [4]–[7]. Pilot newsletters, held regions and other acquired bulletins are not counted as deployed corpus content merely because they exist locally. A publicly downloadable document is not automatically licensed for republication; deployment was not performed.

## III. Baselines and metrics

BM25 uses the existing Unicode tokenizer and k1=1.5, b=0.75, epsilon=0.25. Dense baselines are intfloat/multilingual-e5-base [1] and dense-only BAAI/bge-m3 [2], using pinned local revisions, normalized embeddings, cosine similarity and stable passage-ID ties. E5 uses the official “query: ” and “passage: ” prefixes, 768-dimensional mean-pooled embeddings and a 512-token limit. BGE-M3 uses 1,024-dimensional CLS embeddings with an 8,192-token limit; sparse and ColBERT modes are disabled. CPU float32 inference uses batch size two, seed zero and deterministic algorithms. Models are loaded one at a time; no downloads or tuning occurred during the saved retrieval evaluation.

The query types are monolingual (English query to English corpus), cross-lingual (Hindi query to English corpus) and code-mixed (Hinglish query to English corpus). Language variants share information needs and are not independent samples.

The seven-way comparison uses unchanged query text, exact passage text and all 153 candidates with no crop filter. Equal-weight RRF [3] uses constant 60 and complete input rankings. A separately labeled gate removes non-positive BM25 contributions while retaining original ranks. The app comparison instead uses the existing metadata-enriched E5 representation and supplied crop filters; it is a different setting, not a model-only contest. The content-token lexical-reliability diagnostic is a separate earlier analysis; its findings are not merged into these seven expanded-baseline scores. RRF was used instead of the brief’s weighted-alpha score fusion to combine incomparable lexical and cosine score scales without fitting an alpha; it is a rank-based alternative, not an implementation or evaluation of weighted-alpha fusion.

Recall@K is the mean fraction of required spans fully covered. Complete evidence coverage@K is one only when ALL required spans are covered by the interval union of retrieved passages. Cumulative evidence MRR@K rewards the earliest prefix covering ANY required span and is not conventional passage-level MRR. All use K=1,3,5, exclude explicit unanswerables and preserve all language variants with equal weight. The new appendix separately computes exact passage-ID Precision@K, Hit Rate@K and conventional passage-level MRR@K; none measures factual answer correctness.

For a query q with gold-span set G and Top-K passages R, let C(g,R) equal 1 when their same-document canonical interval union fully covers g. Recall@K = sum(C)/|G|; complete coverage@K = 1 when every g is covered. Cumulative evidence MRR uses 1/r at the earliest prefix r completing at least one g, and zero if none is completed within K. RRF(p) = sum over retrievers of 1/(60 + rank(p)). These definitions avoid awarding a complete multi-part answer for retrieval of only one component.

## IV. Expanded retrieval results

### Key findings

• Unfiltered complete coverage@5: BGE-M3 72.00%, BM25 56.67%, E5 55.00%; BGE-M3 gains 15.33 percentage points over BM25.

• Fusion is K-dependent: gated BGE fusion leads at K=1, but BGE-M3 alone leads at K=3 and K=5; standard BGE fusion reaches 62.67% at K=5.

• The crop-filtered app improves from 91.33% to 95.00% at K=5 through development corrections; this is not a fair model-only or out-of-sample comparison.

• Direct/RAG produces zero/six drafts over 12 calls each; Hindi RAG produces none. Structural success and semantic correctness remain separate.

• A development-only BGE-M3 score threshold gives 86.11% accuracy and 91.86% F1 on the same data used to select it; 32 of 60 negative variants remain false positives.

Table IV separates monolingual English, cross-lingual Hindi-to-English and code-mixed Hinglish retrieval. These language-specific results describe the recorded question variants, not general language capability.

Table I: complete evidence coverage (%) on 300 answerable variants. B+E/B+G denote BM25 fused with E5/BGE-M3; gate is the zero-score diagnostic.

| Method | @1 | @3 | @5 |
| --- | --- | --- | --- |
| BM25 | 36.00 | 52.00 | 56.67 |
| E5 | 28.67 | 46.33 | 55.00 |
| BGE-M3 | 39.33 | 63.67 | 72.00 |
| B+E RRF | 33.67 | 52.67 | 60.67 |
| B+E gate | 35.33 | 54.67 | 62.67 |
| B+G RRF | 39.67 | 55.33 | 62.67 |
| B+G gate | 42.67 | 60.67 | 67.67 |


![figure-unfiltered-k5](figure-unfiltered-k5.png)

Figure 1. Table I at K=5: identical unfiltered inputs; 300 answerable variants. B+E/B+G denote BM25 with E5/BGE-M3.

BGE-M3 improves complete coverage@5 over BM25 by 15.33 percentage points; E5 falls by 1.67 points. Standard BGE-M3 fusion reaches only 62.67%, below dense-only 72.00%; gating reaches 67.67%. No method is declared universally superior. These results supersede neither the original pilot artifacts nor their separately scoped conclusions.

Table II: application complete coverage (%) with identical crop filters and metadata representation. OFF disables all three assistance switches; v2 and v3 enable them.

| App | @1 | @3 | @5 |
| --- | --- | --- | --- |
| OFF | 46.33 | 72.67 | 85.00 |
| v2 ON | 53.00 | 80.00 | 91.33 |
| v3 ON | 63.33 | 88.00 | 95.00 |

Version 3 fixes the erroneous interpretation of English “up” as Uttar Pradesh, adds literal cultivar-code matching and supplies missing climate, manual-weeding and earthing-up topic cues. Matching operates only inside the original 20-candidate window; passage IDs, scores and source content are preserved. Negated codes are not promoted. No query IDs or evidence labels enter inference.

At Top-5 the change yields 11 wins, zero regressions and 289 ties across 300 variants. Complete coverage is 98% English, 96% Hindi and 91% Hinglish; Recall@5 is 99%, 97.5% and 94%. Overall Recall@5 is 96.83% and cumulative evidence MRR@5 is 0.9028. Fifteen variants still miss designated evidence. These improvements follow inspection of development failures, so they cannot establish out-of-sample accuracy.

Table III: unfiltered results at K=5. R is span Recall, CMRR is cumulative evidence MRR and CEC is complete evidence coverage; values shown as percentages. Rows use the same 300 answerable variants.

| Method | R@5 | CMRR@5 | CEC@5 |
| --- | --- | --- | --- |
| BM25 | 61.75 | 54.57 | 56.67 |
| E5 | 59.17 | 50.62 | 55.00 |
| BGE-M3 | 75.92 | 65.04 | 72.00 |
| B+E RRF | 64.75 | 56.02 | 60.67 |
| B+E gate | 66.92 | 58.26 | 62.67 |
| B+G RRF | 66.75 | 60.11 | 62.67 |
| B+G gate | 72.08 | 64.93 | 67.67 |

Table IV: measured complete evidence coverage@5 by language (%); 100 answerable variants per language. Twenty negative variants per language are excluded from these positive-evidence metrics.

| Method | English | Hindi | Hinglish |
| --- | --- | --- | --- |
| BM25 | 80.00 | 19.00 | 71.00 |
| E5 | 77.00 | 40.00 | 48.00 |
| BGE-M3 | 84.00 | 72.00 | 60.00 |
| B+E RRF | 87.00 | 31.00 | 64.00 |
| B+E gate | 87.00 | 37.00 | 64.00 |
| B+G RRF | 89.00 | 37.00 | 62.00 |
| B+G gate | 89.00 | 52.00 | 62.00 |


![figure-language-k5](figure-language-k5.png)

Figure 2. Table IV by language at K=5; 100 answerable variants per language. Negative controls are excluded.

The model comparison is not a monotonic ranking across K: at K=1, gated BGE fusion exceeds BGE alone, while dense BGE leads at K=3 and K=5. Standard fusion can promote weak lexical ties, particularly for Hindi. Gating is an established diagnostic baseline, not a novel contribution. None of these figures is the probability that a displayed answer is correct.

## V. Direct LLM and RAG: separate experiment

A preserved earlier experiment used four wheat information needs in three languages: 12 Direct calls and 12 one-stage RAG calls. Both used the same pinned mlx-community/Qwen3-4B-Instruct-2507-4bit checkpoint [8], temperature zero, seed zero where supported, a 384-token cap and no repairs or retries. Direct received question/language instructions; RAG additionally received E5 evidence. This is not an expanded 360-query generation evaluation.

Table V: output outcomes for twelve attempts per arm.

| Outcome | Direct | RAG |
| --- | --- | --- |
| Attempts | 12 | 12 |
| Valid structure | 8 | 10 |
| Draft answers | 0 | 6 |
| Withholding | 8 | 4 |
| Failures | 4 | 2 |

All twelve citation references in six historical RAG drafts resolved structurally, but that is not proof of entailment. Hindi produced no valid answer drafts, two withholding responses and two failures. Human correctness, completeness and faithfulness remain unscored. A separate nine-case-per-model local generator test is reported below; it must not be merged with the 24-call Direct/RAG comparison. Runtime failures are not successful abstentions. English RAG returned three drafts, one withholding and no failures; Hinglish had the same structural counts, but two drafts used English claims. Each language had four calls per arm. Direct produced no drafts in any language: English had two withholding/two failures, Hindi and Hinglish each three withholding/one failure. These counts do not measure semantic language quality.

Direct used 2,375 input and 2,696 output tokens; RAG used 33,121 input and 2,534 output tokens. Backend prefill/decode totaled 112.57 seconds and 283.19 seconds respectively. E5 retrieval totaled 0.615 seconds, and Qwen loading took 1.442 seconds. Maximum recorded MLX allocation was 3.018 GiB on a 16-GiB Apple Silicon machine. These are observed local-run costs, not serving benchmarks; process RSS and MLX allocations are different measures. Fixed Direct-first ordering and unequal input budgets limit causal interpretation.

## VI. Separate local generator diagnostics

A separate local test used three information needs in three languages: nine attempts per model, six answerable variants and three corpus-relative negatives. Original strict-parser outcomes are retained; later parser changes are not counted as successes. Errors remain in all-attempt accuracy and QA denominators, while decided-only precision/recall/F1 exclude failed and uncertain outcomes. The 8B decided-only F1 of 1.0 covers only 2 of 9 attempts, not superior general answerability. For 4B, decided precision/recall/F1 is 0.8333/1.0000/0.9091 and TP/FP/TN/FN is 5/1/0/0; for 8B it is 1.0000/1.0000/1.0000 and 2/0/0/0. Both exact-match scores are zero. Token overlap is not entailment; neither model resolved Hindi/Hinglish reliability or replaced the working summary mode.

Table VI: separate nine-attempt generator diagnostics. Coverage and all-attempt answerability accuracy (Acc.) are percentages; EM is 0.00% for both models.

| Model | Fail / 9 | Coverage | Acc. | Token F1 |
| --- | --- | --- | --- | --- |
| 4B | 3 | 66.67 | 55.56 | 0.4440 |
| 8B | 7 | 22.22 | 22.22 | 0.1252 |

## VII. Fifteen difficult cases and failure handling

The table preserves the case IDs and saved outcomes. D01–D09 are selected pairs from the historical wheat QA run; D10–D15 are selected application development checks. Selection was purposive, not a random error-rate estimate.

The application v3 retest separately retains all 15 remaining retrieval misses with query IDs and missing evidence IDs. Multipart sowing, spacing, quantity and regional questions remain difficult.

Table VII: difficult cases. EN = English; HI = Hindi; HING = Hinglish. Application ranks are saved development retests, not new results.

| ID | Lang. | Failure type | Lesson / saved observation |
| --- | --- | --- | --- |
| D01 / IN06 | EN | Schema; unsupported explanation | Direct adds unsupported nutrient mobility. RAG E1 preserves younger/lower leaves; structure is not entailment. |
| D02 / IN06 | HI | False absence; language | Relevant E1 was retrieved but RAG withheld in English. Direct hit the token limit; assess evidence use separately. |
| D03 / IN06 | HING | Qualifier reversal; added action | RAG E1 reverses a leaf-tip qualifier, omits an exception and adds fertilizer action; English claims. Check each qualification. |
| D04 / IN07 | EN | Local-term confusion | Direct withholds but guesses plot term means water volume. RAG E1 preserves heavy/light plot counts; distinguish units. |
| D05 / IN07 | HI | Output exhaustion | E2 provides both counts; raw RAG mapping is present but JSON truncates. Keep failure in the denominator. |
| D06 / IN10 | EN | Schema; multipart comparison | Direct fails schema with unsupported/inconsistent details. RAG E1/E2 preserves grain versus ear; both descriptions are needed. |
| D07 / IN10 | HI | Repetition | Both descriptions E1/E3 retrieved; RAG repeats during first claim. This is generation failure, not retrieval failure. |
| D08 / IN10 | HING | Crop drift; damaged semantics | Direct changes crop and fails schema. RAG E1/E2 resolves, but grain/ear/rachis wording is unreliable; citations cannot repair meaning. |
| D09 / IN14 | EN | Overbroad absence claim | Both withhold. RAG scopes absence to evidence; Direct broadens it. No cutoff in 15 passages does not mean universal absence. |
| D10 / app 3 | EN | Spacing / variety ambiguity | Old ON/OFF miss spacing; two-rowed variety leads. Revised ON rank 1, OFF unchanged; inspect body meaning. |
| D11 / app 4 | HING | Regional irrigation distractors | Old OFF misses; old ON rank 3 behind seed/rotation mentions. Revised ON rank 1; incidental irrigated labels are not instructions. |
| D12 / app 5 | HING | Romanized inflection | Feminine sowing form unresolved: old rank 5, revised ON rank 1. Preserve spring; maturity is not planting time. |
| D13 / app 1 | HI | Geographic exceptions | Punjab first; Haryana/Delhi formerly second. Revised ON removes incompatible region, retains conditional October warning. |
| D14 / app 8 | HI | Multipart regional quantities | UP first; Tamil Nadu removed in revised ON, leaving three candidates. Different seed rates share one spacing statement. |
| D15 / app 9 | HI | Cultivation-system conflict | Sole-crop comparison stays first; old intercropping rank 2 excluded by revised ON with nursery/transplanting conflicts. Preserve subtype conditions. |

## VIII. Demonstration and remaining limitations

Run scripts/start_local_app.sh with the existing private corpus, pinned E5 cache and source-linked language cards. DEMO.md gives six scripted queries: two per language, including one unsupported request. Show the source page, region and season beside each response. The 26-topic catalogue covers wheat (4), barley (6), spring maize (5), chickpea (6) and mustard (5); it does not provide general diagnosis or invent pesticide dosages.

### Final application reliability check

Saved functional checks used 30 development questions: 20 answer candidates and ten boundary controls. Before wording corrections, four candidates answered and all ten controls declined; afterwards, all 20 candidates answered and all ten controls declined. Target evidence was already in Top-5 for every answer candidate. These are matching and refusal checks, not factual-accuracy measurements.

A separately frozen fresh set had ten answer candidates and five controls. Seven candidates answered and all five controls declined: 12 of 15 matched proposed behavior. Three phrasings still failed despite target evidence at rank 1: “growing wheat,” Hindi time wording, and separated Romanized seed-quantity wording. Language detection matched all 45 questions, citation bindings resolved, and generator calls were zero. No further tuning was performed on that fresh set.

## IX. Assignment alignment and limitations

Implemented assignment areas include lexical/dense retrieval, language comparisons, hybrid retrieval, Direct/RAG generation, negative controls and 15 difficult cases. General multilingual generated QA remains incomplete: the bounded summary mode is an engineering fallback, not proof of RAG reliability. Source dates, jurisdictions and cultivation exceptions constrain applicability. Cosine scores are not calibrated answer confidence; no held-out superiority or statistical significance is claimed.

The current report-polish verification passed 741 Python tests and 18 frontend tests. Earlier optimized-Python checks and protected-file counts remain recorded in their dated reports. Startup and demonstration checks are recorded separately in DEMO.md. Restricted source text, raw annotations, weights and experiment outputs remain local and Git-ignored; the source-text-free submission query export is distributed separately.

## X. Reproducibility and conclusion

The expanded corpus fingerprint begins 7ee6233cc5ac96bd; the unchanged dataset SHA-256 begins 3b7b50ecb810086d. Exact identifiers, source hashes, per-query rankings, settings, token diagnostics and all K-specific metrics are retained in the local manifests. The principal conclusion is conditional: BGE-M3 improves the unfiltered provisional retrieval comparison, while explicit application context and targeted engineering changes improve the crop-filtered app. Reliable evidence-grounded answer generation remains a separate open requirement. The final application wording fixes were assessed only in separate functional checks; the reported retrieval metrics refer only to their saved historical configurations.

## XI. Answers to the research questions

Dense versus lexical. Table I shows BGE-M3 exceeding BM25 at K=1, 3 and 5, including 72.00% versus 56.67% complete coverage@5; E5 instead reaches 55.00% at K=5. This supports a model-specific development finding, not a claim that every dense retriever wins.

Hybrid robustness. Tables I and IV show a trade-off: gated BGE fusion reaches 42.67% at K=1 versus BGE-M3’s 39.33%, but falls behind at K=5 (67.67% versus 72.00%). Standard BGE fusion reduces Hindi coverage@5 from 72.00% to 37.00%, so this fixed RRF configuration does not establish uniform robustness; weighted-alpha fusion was not tested.

RAG versus Direct unsupported answers. Table V records zero Direct drafts and six RAG drafts in 12 attempts per arm, with four versus two failures. Table VII contains unsupported statements and semantic errors, but Direct’s zero valid drafts mixes withholding with output-format failure; this small sample cannot quantify a reduction in hallucinations or certify RAG faithfulness.

Code-mixed versus monolingual difficulty. Table IV gives English/Hinglish coverage@5 of 80.00%/71.00% for BM25, 77.00%/48.00% for E5 and 84.00%/60.00% for BGE-M3. Hinglish is harder for these matched variants, but shared information needs, wording choices and the small development sample limit generalization; Hindi is separately cross-lingual.

## XII. Development answerability detector

Using only saved top-1 scores, predict ANSWERABLE when score ≥ threshold and UNANSWERABLE otherwise. One global threshold per method maximizes accuracy over all 360 variants (300 positives, 60 negatives); ties prefer fewer false positives, then the higher threshold. Language subsets reuse the global threshold. This explicitly requested threshold fit is the only new fitting step: no retrieval model, ranking or application setting is retuned, and the detector is not deployed.

BGE-M3 is the headline detector because it led the existing unfiltered comparison, not because a new detector was selected after scoring. Its threshold is 0.4613127112388611. Tables VIII–IX show the same-data development result: it detects only 28 of 60 negatives and incorrectly rejects 18 of 300 answerable variants. The always-answerable baseline has 83.33% accuracy, 83.33% precision, 100.00% recall and 90.91% F1; accuracy alone masks class imbalance. No held-out answerability estimate follows.

Table VIII: BGE-M3 answerability (%), using the same globally fitted threshold for every language. ANSWERABLE is the positive class. Overall N=360; each language N=120 (100 positive, 20 negative).

| Scope | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Overall | 86.11 | 89.81 | 94.00 | 91.86 |
| English | 85.83 | 85.47 | 100.00 | 92.17 |
| Hindi | 79.17 | 85.71 | 90.00 | 87.80 |
| Hinglish | 93.33 | 100.00 | 92.00 | 95.83 |

Table IX: confusion counts at that threshold. TP/FN are answerable queries accepted/rejected; FP/TN are negative queries accepted/rejected. These are query-level classification outcomes, not judgments that retrieved text fully answers a question.

| Scope | TP | FP | TN | FN |
| --- | --- | --- | --- | --- |
| Overall | 282 | 32 | 28 | 18 |
| English | 100 | 17 | 3 | 0 |
| Hindi | 90 | 15 | 5 | 10 |
| Hinglish | 92 | 0 | 20 | 8 |

Hinglish’s 93.33% answerability accuracy must not be read as easier retrieval: the shared global threshold interacts with language-specific score distributions. English rejects only 3 of 20 negatives; Table IV separately measures retrieval difficulty.

The supplementary answerability.csv reports the same protocol for all seven methods, overall and per language, without changing score scales. BM25 and both gated RRF detectors maximize accuracy by predicting every query answerable (83.33% accuracy); zero lexical scores are therefore accepted by that fitted BM25 rule. E5 reaches 84.17%, standard E5 fusion 84.44%, and standard BGE fusion 84.17%. These weak negatives and same-data fitting do not justify using the thresholds as live abstention rules.

## Appendix A. Standard passage retrieval metrics

Table X uses the provisional whole-passage references described in Section II. A relevant result must match an explicitly designated target passage ID. Precision@K is the number of relevant retrieved IDs divided by K; Hit Rate@K is one if any target appears; conventional passage MRR@K is the reciprocal rank of the first target within K, otherwise zero. Means include only the 300 answerable variants; the 60 negatives are excluded. Saved order, including deterministic zero-score ties, is unchanged. This can undercount alternative valid evidence; a hit does not imply ALL-span completeness.

Table X: standard passage metrics (%); P = Precision, Hit = Hit Rate, MRR = conventional passage-level MRR. The full precision CSV additionally records language subsets. MRR happens to equal the saved cumulative-evidence MRR here because exact target passage hits complete a designated span; the definitions remain distinct.

| Method | K | P@K | Hit@K | MRR@K |
| --- | --- | --- | --- | --- |
| BM25 | 1 | 46.67 | 46.67 | 46.67 |
| BM25 | 3 | 22.89 | 62.33 | 53.50 |
| BM25 | 5 | 15.07 | 67.00 | 54.57 |
| E5 | 1 | 43.33 | 43.33 | 43.33 |
| E5 | 3 | 21.44 | 56.33 | 49.06 |
| E5 | 5 | 14.80 | 63.33 | 50.62 |
| BGE-M3 | 1 | 56.00 | 56.00 | 56.00 |
| BGE-M3 | 3 | 28.00 | 72.00 | 63.28 |
| BGE-M3 | 5 | 19.00 | 79.67 | 65.04 |
| B+E RRF | 1 | 48.00 | 48.00 | 48.00 |
| B+E RRF | 3 | 23.67 | 62.67 | 54.56 |
| B+E RRF | 5 | 16.07 | 69.00 | 56.02 |
| B+E gate | 1 | 50.00 | 50.00 | 50.00 |
| B+E gate | 3 | 24.56 | 65.33 | 56.89 |
| B+E gate | 5 | 16.60 | 71.33 | 58.26 |
| B+G RRF | 1 | 54.00 | 54.00 | 54.00 |
| B+G RRF | 3 | 24.78 | 65.00 | 58.78 |
| B+G RRF | 5 | 16.60 | 71.00 | 60.11 |
| B+G gate | 1 | 58.00 | 58.00 | 58.00 |
| B+G gate | 3 | 27.22 | 71.00 | 63.67 |
| B+G gate | 5 | 18.00 | 76.67 | 64.93 |

The derived query export contains query_id, language, query_text, the proposed answerable flag and target_passage_ids, with no source text or reference answers. It is included in the repository submission package as submission/qa-set.jsonl for instructor review; it is a source-text-free copy, not a new verified dataset. Original group identities, dataset hashes and annotation status are retained in the source artifacts and export notes. These derived analyses do not replace the saved benchmark reports.

## References

[1] L. Wang et al., “Multilingual E5 Text Embeddings: A Technical Report,” arXiv:2402.05672, 2024. https://arxiv.org/abs/2402.05672.

[2] J. Chen et al., “M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation,” arXiv:2402.03216, 2024, revised 2025. https://arxiv.org/abs/2402.03216.

[3] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, “Reciprocal rank fusion outperforms Condorcet and individual rank learning methods,” SIGIR, pp. 758–759, 2009, doi:10.1145/1571941.1572114.

[4] Punjab Agricultural University, Ludhiana, Package of Practices for Crops of Punjab Rabi 2025–26, 2025-08. https://pau.edu/content/ccil/pf/pp_rabi.pdf

[5] Directorate of Maize Research (ICAR); hosted by ICAR-IIMR, Maize Production Technologies in India, 2011. https://www.iimr.res.in/storage/publications/bulletins/Maize-production-technologies-03012017.pdf

[6] Indian Council of Agricultural Research, ICAR Rabi Agro Advisory for Farmers 2021–22, 2021-09. https://icar.org.in/sites/default/files/Circulars/Rabi-Agro-Advisory-2021-22.pdf

[7] Tamil Nadu Department of Agriculture; TNAU crop guide, Crop Production Guide — Bengalgram excerpt, publication date not established. https://tnagriculture.in/dashboard/CPG/04_Bengalgram.pdf

[8] MLX Community, Qwen3-4B-Instruct-2507-4bit, model repository; pinned revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b. https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit.
