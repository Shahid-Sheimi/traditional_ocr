# Section 4.2: Hybrid OCR Fallback Proposal

## Objective

Selectively invoke a vision-capable LLM (e.g. GPT-4V, Claude 3 Sonnet) only for image regions where the traditional OCR pipeline's confidence falls below a dynamic threshold, preserving verbatim fidelity while maintaining cost-efficiency.

## Confidence Threshold Definition

**Multi-level threshold** based on per-word confidence distribution:

- **Region-level confidence** = mean(word_confidences) within that region (e.g., a line or word-bounding-box).
- Compute **dynamic threshold** per image:
  1. Sort all region confidences within the image.
  2. Set threshold = 15th percentile (or median - 1.5 * IQR) to account for image-specific lighting/baseline variation.
  3. Flag any region with confidence < threshold for LLM review.
- **Alternative global threshold**: If runtime simplicity needed, use static threshold of 0.75 (tuned on validation set to maximise SFS).

**Threshold tuning**: Collect 100 images with known ground truth. For each, compute SFS contribution per region; sweep thresholds and pick point where marginal SFS gain per additional LLM call drops below cost-benefit break-even (e.g., 1% SFS improvement costs > $0.01).

## Merge Logic

1. OCR Engine outputs JSON: `[{"text": "...", "confidence": 0.xx, "bbox": [x1,y1,x2,y2]}, ...]`
2. For each region with confidence below threshold:
   - Crop image patch to bounding box (+10% padding)
   - Send to Vision LLM with prompt: *"Transcribe the exact text shown in this image patch. Preserve spelling, punctuation, and case exactly. Do not correct or normalise."*
   - Replace OCR's text with LLM's transcription **only for that region**.
3. Reassemble full text by reading regions in reading-order (top-to-bottom, left-to-right).
4. Flag the entire sentence (containing any LLM-corrected region) in storage via `agent_path: ["ocr","llm_fallback"]`.

**Merge conflict handling**: If OCR and LLM give wildly different strings (edit distance > 50%), flag for human review and keep the OCR version (more conservative: preserve original rather than risk over-correction).

## Guardrails Against Unwanted Correction

Even with the prompt, LLMs may "fix" obvious typos. To prevent this:

1. **Fidelity prompt injection**: Prepend a system instruction with explicit examples of non-standard forms that must be preserved verbatim, including the exact source tokens.
   - *"If you see 'gots', output 'gots' exactly, not 'got'."*
2. **Post-LLM verification**: Compare LLM output against OCR; if LLM changed any alphabetic token that wasn't flagged as low confidence, discard the LLM result and keep OCR (conservative rule).
3. **Character-level confidence**: If LLM confidence (token log-probability) is low on a token it changed, prefer OCR token.
4. **Rate limiting**: LLM calls limited to 5% of total images per hour to avoid runaway costs if confidence calibration drifts.

## Evaluation: Does Hybrid outperform traditional-only?

**A/B test design**:
- Randomly sample 500 images from live stream.
- Run two pipelines in parallel (orchestrated):
  - **Baseline**: OCR-only (no LLM).
  - **Treatment**: Hybrid (OCR + selective LLM fallback).
- Compute per-image:
  - **SFS** (primary metric)
  - **CER** (secondary)
  - **Cost** ($/page) = OCR_compute + LLM_calls * price_per_call
  - **Latency** (time to final result)
- Hypothesis test: Paired t-test on SFS scores across images. Reject H0 if p < 0.05 and mean ΔSFS > 0.02 absolute.
- **Winning condition**: Treatment achieves ≥2 percentage point SFS lift with < $0.02/page extra cost and <200ms median latency overhead.

**Pass/fail criteria before production**:
- SFS improvement statistically significant.
- No regression in precision of category classification (since LLM could change sentence structure).
- LLM fallback rate < 5% of regions (otherwise system too expensive).