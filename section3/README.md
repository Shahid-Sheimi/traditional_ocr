# Section 3: System Design & Model Lifecycle

## 3.1 End-to-End Architecture

### Components & Data Flow

```
┌────────────┐
│  REST API  │  POST /upload-image  (multipart/form-data)
│  (FastAPI) │
└─────┬──────┘
      │ image bytes + metadata
      ▼
┌─────────────────┐
│  Task Queue     │  Redis / Celery / RQ
│  (async jobs)   │  job payload: {user_id, image_path}
└────────┬────────┘
         │ enqueue
         ▼
┌─────────────────────────┐
│  OCR Worker Process     │  Pulls job from queue
│  (Celery worker)        │
└───────────┬─────────────┘
            │
            ▼ (load image, run preprocessing from Task 1.1)
    ┌───────────────────────┐
    │  Preprocessing Step   │  - Deskewing
    │  (opencv + numpy)     │  - CLAHE contrast
    └───────────┬───────────┘  - Median denoise
                │
                ▼ (preprocessed image)
    ┌─────────────────────────┐
    │  OCR Engine Selector   │  Chooses Doctr→Paddle→Azure fallback chain
    │  (task_1_2_ocr_pipeline)│  Returns raw text + bounding boxes + confidence per word
    └───────────┬─────────────┘
                │ (raw text string)
                ▼
    ┌───────────────────────┐
    │  Text Segmenter      │  Split into sentences (rule-based from Task 1.2)
    │  (regex + heuristics)│  Sends list[sentences] to scheduler
    └───────────┬───────────┘
                │
                ▼
┌───────────────────────────┐
│  Classification Scheduler │  Batches sentences (configurable batch_size, default=50)
│                            │  Dispatches one batch API call to Classifier Agent
└───────────┬───────────────┘
            │ batch JSON payload
            ▼
┌───────────────────────────┐
│  Classifier Agent (LLM)   │  Returns per-sentence: {category, reasoning}
│  Prompt: classifier.md    │  Orchestrator inspects category in code
└───────┬───────┬───────────┘
        │       │
        │       └─────────────┐                              ┌───────┐
        │                       └─ category=="Incomplete" ──→│Embedded│
        │                                                 │ Agent │
        └─ other categories ──────────────────────────────→ store │
                                                              │ (LLM)
                                                              └───────┘
                                                                   │
                                                                   ▼
                        ┌─────────────────────────────────────────────────┐
                        │  Unified Storage (PostgreSQL + S3)              │
                        │  Columns:                                       │
                        │  - id, image_id, sentence_text                  │
                        │  - category, agent_path (JSON array)            │
                        │  - embedded_sentences (JSONB), confidence       │
                        │  - raw_ocr_text, created_at                     │
                        └───────────┬─────────────────────────────────────┘
                                    │
                        ┌───────────┴───────────┐
                        │ Retrieval Endpoint    │  GET /sentences?image_id=...
                        │ (FastAPI + SQLAlchemy)│  Returns JSON with all fields
                        └───────────────────────┘
```

**Key boundaries:**

- **OCR pipeline ends** at the Text Segmenter output: list of clean sentence strings.
- **Agentic classification begins** at the Classification Scheduler. The boundary is clean — the scheduler receives plain text sentences and returns structured classification results.

**Throughput design (500 images/hour):**

- Average 15 sentences per image → ~7500 sentences/hour ≈ 2.1 sentences/sec
- Classifier batch size 50 sentences → ~0.15 calls per second (1 call every 6–7 seconds on average)
- Embedded Agent called only for Incomplete fractions (~10–20% → ~0.3–0.4 calls/sec)
- Easily handled by GPT-4 tier 1 rate limits (3000 RPM)

---

## 3.1.2 Two Most Likely Failure Points

### Failure Point 1: Classifier Agent LLM Rate-Limit / Outage

**Detection**: HTTP 429 or 5xx from OpenAI API; tenacity `RateLimitError` after retries or `APIConnectionError`.

**Recovery Strategy**:
1. **Circuit breaker** — after 3 consecutive failures, open circuit for 30s. All classification requests during that window are queued in local Redis for later retry.
2. **Fallback to cached model** — maintain a lightweight on-device keyword-based classifier (e.g., simple regex for conjunctions, subordinator presence). Use it when circuit open to avoid total outage; results stored with `agent_path: ["fallback"]`.
3. **Automatic failover to alternative LLM** — if primary model (GPT-4) fails, switch to Claude or a local model (Llama 3 8B) for the duration, flagged with `alternative_model_used` metadata.
4. **Alerting** — PagerDuty/Slack alert on circuit open > 1 minute.

### Failure Point 2: OCR Quality Degradation on Specific Image Types

**Detection**: Real-time monitoring dashboard tracking per-image median confidence score (from OCR engine). Compute rolling 1-hour median and 95th percentile. Alert if median drops 15% below baseline or if 95th percentile falls below 0.85.

**Recovery Strategy**:
1. **Automatic engine fallback** — If Doctr confidence low for N consecutive images, switch next job to PaddleOCR for 10 minutes, then try back.
2. **Per-region re-scoring** — For images with confidence drop, re-run low-confidence bounding boxes through Azure Read API (paid fallback) if available.
3. **Manual review queue** — Flag images below confidence threshold for human verification; reroute to separate queue to avoid blocking pipeline.
4. **Metrics logging** — store per-image confidence histogram in S3 for offline forensic analysis to identify systematic issues (e.g., new scanner model, paper type).

**Instrumentation for verbatim transcription fidelity** (Question 3):
- **Probe character sets**: Embed synthetic text snippets with known non-standard spellings into test images (e.g., "gots", "wanna", "finna") that are not in OCR engine dictionaries. Track exact-match rate on these probe tokens across time. Alert if match-rate < 98%.
- **Per-token entropy**: Compute distribution of word-level confidences; sudden shift towards higher entropy (more uncertain predictions) may indicate quality change even if median looks stable.
- **Ground-truth regression set**: Maintain a 100-image validation set with full verbatim transcription; run OCR on it nightly and compute raw CER (character error rate) but broken into normalisation errors vs. random errors. If normalisation errors increase >5% week-over-week, trigger incident.

---

## 3.2 Classification Model Deprecation Migration Plan

**Scenario**: Current LLM (e.g., GPT-4) announced deprecated, 90-day migration window. Three candidate replacements: GPT-4.5, Claude-3.5-Sonnet, Llama-3-70B (self-hosted).

### Step-by-Step Migration

1. **Week 1–2: Benchmarking**
   - Assemble dev set: 200 labelled sentences (stratified across 5 categories, include Incomplete edge cases).
   - Run all 3 candidates through current Classifier prompt; record responses.
   - Compute metrics: macro-F1, per-category precision/recall, Incomplete F1 (weighted 2× for priority).
   - Evaluate cost ($/1k tokens), latency (P50, P99), token usage (prompt + completion).
   - Decision gate: pick model with macro-F1 within 2% of best AND cost < $X/threshold AND acceptable latency (<500ms P95).

2. **Week 3: Integration Testing**
   - Update `classifier.py` model identifier; add environment variable `CLASSIFIER_MODEL_NAME`.
   - Run integration test suite (including Incomplete routing trigger) with new model.
   - Check for systematic parsing differences (e.g., different JSON formatting, extra fields).
   - If model changes JSON style, adapt parser in `_parse_classifier_response()`.

3. **Week 4: Canary Deployment**
   - Deploy to staging with 1% production traffic mirroring (copy of live requests).
   - Compare responses between old and new model on same inputs; log disagreements.
   - Review disagreement samples manually; ensure no regression on Incomplete detection.
   - If <2% divergence and no critical error mode, proceed.

4. **Week 5–6: Gradual Rollout**
   - Increase traffic: 10% → 30% → 60% → 100% (1-week intervals).
   - At each step: monitor classification distribution (category proportions should stay stable), error rate (exceptions), and cost.
   - Automated rollback trigger: If Incomplete detection rate (as % of total) shifts by >5% from baseline, or if exception rate > 0.1%, auto-rollback to previous model.

5. **Week 7–8: Embedded Agent Migration**
   - Embedded Agent uses the same base model; repeat same benchmark-and-canary process independently.
   - Can run Classifier on GPT-4.5 while Embedded still on GPT-4 (mixed-model) if both use same provider; otherwise coordinate cutover.
   - Ensure起码 embedded agent's extraction format unchanged.

**Rollout strategy**: **Canary deployment with traffic splitting** (not shadow mode). Shadow mode would double LLM costs unnecessarily. Weighted routing at the API gateway (or Celery task routing) sends a percentage of jobs to the new model; results stored in `model_version` column. Enables roll-forward on success; rollback on anomaly.

**Simultaneous vs Independent migration**: Migrate **independently** to allow Classifier to move faster while Embedded Agent undergoes separate validation. The routing logic doesn't depend on both using the same model.

### Minimum Test Suite Before Cutover

1. **Unit tests** (already present): all parse functions handle new model output.
2. **Integration tests**:
   - `test_full_pipeline_normal_batch`: batch of mixed categories → correct classifications.
   - `test_incomplete_routing_embedded_called`: at least one Incomplete sentence produces `agent_path=["classifier","embedded"]`.
   - `test_incomplete_no_embedding_found`: Incomplete sentence with no recoverable clause returns empty embedded_sentences.
   - `test_embedded_multiple_sentences`: Incomplete fragment with two recoverable clauses returns both; highest complexity type recorded.
   - `test_rate_limit_retry`: simulate 429 on first call; verify retry succeeds.
   - `test_missing_items_retry`: Classifier returns array shorter than input; missing items retried individually.
   - `test_cost_per_batch`: measure token usage for batch size N; ensure it stays within budget.
3. **Regression test**: Run full dev set; macro-F1 no worse than 1% absolute.
4. **Load test**: 500 images/hr throughput sustained; 99th percentile latency < 5s per sentence.
5. **Canary validation**: 1-hour canary; compare Incomplete-rate time series with baseline (Kolmogorov–Smirnov test for distribution shift); p > 0.05 required.

---

## 3.3 The Fidelity vs. Correction Trade-off

Standard OCR metrics (Character Error Rate, Word Error Rate) treat all edit operations equally. Substituting a non-standard spelling ("gots") with its standard form ("got") counts as one character error, the same as accidentally dropping a pixel that turns "the" into "te". This averaging perverts a verbatim-transcription objective: an OCR system optimised for minimum CER will learn to normalise non-standard spellings because that reduces error count against a gold standard that uses standard spelling. In other words, the metric rewards the very behaviour we want to suppress.

Consider a handwritten note that reads "I gots to go." A CER of 0.111 (one character substitution) might look acceptable, yet the system has silently erased a dialectal marker. Downstream tasks (dialect analysis, authorship attribution, sociolinguistic study) would misattribute the speaker's voice. Verbatim fidelity demands preservation of intentional variation, not fluency.

To preserve non-standard forms, the pipeline must explicitly **disable correction**:

- **No binarisation or morphological closing** in Task 1.1 — these can merge strokes and make a distinctive character look like a common one.
- **Character-level confidence per region** — Doctr/Paddle provide per-glyph bounding boxes and confidences; keep these alongside raw pixel data.
- **No spell-check post-processing** — commonly added in OCR pipelines; must be turned off for verbatim mode.
- **Preserve raw unicode** — avoid NFC/NFD normalisation that could standardise ligatures or diacritics.

**Custom fidelity metric**: Introduce a **Source-Fidelity Score (SFS)** that weights edits differently based on whether they constitute a normalisation of a non-standard token to a standard one. Implementation:

1. Tokenise both gold and predicted strings at character level.
2. Align with edit script (Levenshtein). For each substitution:
   - If gold token ∈ dictionary of known non-standard forms AND predicted token = standard form → penalty = 2×.
   - If gold token is standard AND predicted is non-standard → penalty = 2× (preserve oddity).
   - Otherwise penalty = 1.
3. Compute adjusted cost / length. SFS = 1 - adjusted_cost_norm.

Higher SFS indicates better preservation of source text quirks.

**CI/CD integration**: Every nightly run executes the fidelity suite (50 probe images containing deliberate non-standard spellings and idiosyncratic punctuation). The CI job computes SFS and raw CER. If SFS drops below 0.98 or if the normalisation-substitution rate increases >2% week-over-week, deployment blocks. This guards against the insidious case where CER remains stable but the model grows more aggressive at "correcting" intentional variation.

---

## Section 3 Deliverables Summary

- **3.1**: Components diagram, two failure points with detection/recovery, verbatim-fidelity instrumentation ✓
- **3.2**: 8-week migration plan with benchmarking, canary rollout, independent agent migration, minimum test suite ✓
- **3.3**: Fidelity vs correction essay explaining CER failure mode, safeguards, and SFS metric ✓