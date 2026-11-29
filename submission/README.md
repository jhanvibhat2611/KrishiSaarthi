# Instructor submission package

- [Presentation-ready report (PDF)](KrishiSaarthi_Report.pdf)
- [Editable report (Word)](KrishiSaarthi_Report.docx)
- [Report source (Markdown)](report.md)
- [QA development set (JSONL)](qa-set.jsonl)

The QA file contains 360 query variants across 120 nominal information needs, with 120 variants per language: English, Hindi and Hinglish. There are 300 proposed answerable variants and 60 corpus-relative negative controls. Fields are query_id, language, query_text, answerable and target_passage_ids. It contains no source passages, reference answers, personal reviewer information or credentials.

**Provisional AI-authored labels; human review pending.** This export is a byte-identical submission copy of the existing derived query file. It neither creates verified gold labels nor changes the original annotations. Shared language variants and development exposure mean it is not an independent held-out benchmark. Negative controls use four easy template families. Target IDs are references to privately held passages; a fresh public clone cannot resolve their text without the authorized original corpus.

The expanded application corpus fingerprint is `7ee6233cc5ac96bd3317210b6719607701ddbb5bf2a6f8347074a5583c7a24d2`. The original expanded dataset SHA-256 is `3b7b50ecb810086dc3aaed9bb2a7fd3069afea39040d50cc865fc60058d825cb`. This is separate from the signed 15-passage wheat pilot.

Raw PDFs, extracted text, original annotations, research run outputs, review records, model weights and caches remain excluded from Git. Only the authorized source-text-free submission export, report and aggregate figures are included here. No instructor delivery or human sign-off is implied by repository publication.

## Presentation cautions

- BGE-M3 answerability is 86.11% accuracy / 91.86% F1 versus the always-answerable baseline 83.33% / 90.91%; it rejects only 28/60 negatives. The threshold was fitted and evaluated on the same development data and is not deployed.
- Hinglish's high answerability accuracy reflects interaction between one global threshold and score distributions, not easier retrieval. English rejects only 3/20 negatives.
- Direct/RAG has only 12 attempts per arm and no human factual scoring. Zero Direct drafts mixes format failures with withholding.
- The app's 95% coverage is a development retest, not out-of-sample accuracy. The separate frozen fresh functional set matched proposed behavior on 12/15 cases, not human-verified factual correctness.

QA export SHA-256: `5ac07ed28da76d1b211d95b520f0695702cb3494a17f636209f4df99e0b62954`.
