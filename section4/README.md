# Section 4: Bonus Tasks

## Task 4.1 — Source-Fidelity Score (SFS) Metric

**Formal definition**: SFS is 1 minus a normalised Levenshtein edit distance where substitutions that convert a non-standard form into its standard equivalent are penalised more heavily (cost=2 per character) than random errors (cost=1 per character). This weights fidelity to the source text's idiosyncrasies.

**Implementation**: `section4/source_fidelity.py` provides `sfs(ground_truth: str, predicted: str) -> float`.

**Worked examples** (from `source_fidelity.py`):
1. GT: `"I gots to go"` (dialectal), Pred: `"I got to go"` (normalised)
   - CER = 0.125 (1 char sub out of 9)
   - SFS = 0.000 (full penalty for normalising "gots"→"got")
2. GT: `"I gots to go"`, Pred: `"I goys to go"` (random typo)
   - CER ≈ 0.111
   - SFS ≈ 0.889 (typo penalised less than systematic normalisation)

**Edge case**: When the gold transcription itself contains an error (e.g., scanner misread), SFS treats a correct prediction as an error because it differs from gold. This is unavoidable absent a perfect source; SFS assumes gold is the fidelity reference.

---

## Task 4.2 — Hybrid OCR Fallback

**Threshold**: Per-image dynamic confidence threshold using the 15th percentile of region-level confidences. Low-confidence regions trigger a vision LLM.

**Merge**: Assemblage in reading order; LLM output replaces only the flagged region. If OCR and LLM disagree wildly, fall back to OCR.

**Guardrails**:
- Prompt explicitly forbids correction.
- Discard LLM result if it alters any token not previously flagged low-confidence.
- Limit LLM calls to ≤5% of total images.

**Evaluation**: A/B test comparing SFS lift vs cost/latency. Winning condition: +2% SFS, < $0.02/page extra, <200ms median latency overhead.

See `section4/hybrid_ocr_fallback.md` for full proposal.