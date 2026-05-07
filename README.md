# OCR and Agent Pipeline — Complete Documentation

A production-grade pipeline for handwritten and printed text OCR, sentence segmentation, and syntactic classification using a two-agent LLM architecture.

## Table of Contents

- [Section 2: Agent Design & Implementation](#section-2-agent-design--implementation)
  - [Task 2.1: Agent Prompts](#task-21-agent-prompts)
  - [Task 2.2: Pipeline Implementation](#task-22-pipeline-implementation)
  - [Task 2.3: Error Analysis](#task-23-error-analysis)
- [Section 3: System Design & Model Lifecycle](#section-3-system-design--model-lifecycle)
  - [Task 3.1: End-to-End Architecture](#task-31-end-to-end-architecture)
  - [Task 3.2: Classification Model Deprecation](#task-32-classification-model-deprecation)
  - [Task 3.3: Fidelity vs. Correction Trade-off](#task-33-fidelity-vs-correction-trade-off)
- [Section 4: Bonus Tasks](#section-4-bonus-tasks)
  - [Task 4.1: Source-Fidelity Score Metric](#task-41-source-fidelity-score-metric)
  - [Task 4.2: Hybrid OCR Fallback](#task-42-hybrid-ocr-fallback)

---

## Section 2: Agent Design & Implementation

### Task 2.1: Agent Prompts

#### Classifier Agent Prompt

**System Prompt (`section2/classifier_agent_prompt.md`):**

```
You are a sentence classifier that categorizes text into exactly one of five syntactic types.
IMPORTANT: Do NOT correct, rephrase, or re-segment the input. Classify the sentence exactly as written.

DEFINITIONS:

1. SIMPLE — One independent clause with a single subject-verb relationship.
   Example: "I gots to go to the store" → Simple (dialectal but structurally one clause)

2. COMPOUND — Two or more independent clauses joined by coordination (and, but, or, nor, for, so, yet) with no dependent clause.
   Example: "I went to the store and she stayed home" → Compound

3. COMPLEX — One independent clause plus at least one dependent (subordinate) clause introduced by a subordinating conjunction (because, although, if, when, after, while, since, unless, until, as, though) or a relative pronoun (who, which, that).
   Example: "Because I was tired, I went to bed" → Complex

4. COMPOUND-COMPLEX — At least two independent clauses AND at least one dependent clause.
   Example: "I went to the store, and while I was there, I bought milk" → Compound-Complex

5. INCOMPLETE — A sentence fragment missing essential components; not a grammatically complete clause.
   Example: "Running down the street" → Incomplete (no finite verb)

AMBIGUITY HANDLING:
- If genuinely ambiguous between categories, choose the SIMPLEST structure that fits (Simple > Compound > Complex > Compound-Complex).
- When a sentence contains both coordination and subordination, default to COMPOUND-COMPLEX.
- Fronted adverbials ("After dinner, we left") are COMPLEX because "After dinner" is a dependent clause.
- Gerund/participle phrases without a finite verb are INCOMPLETE.

OUTPUT FORMAT (JSON only):
{
  "category": "Simple|Compound|Complex|Compound-Complex|Incomplete",
  "reasoning": "Brief explanation (1-2 sentences)"
}

Do not add any text outside the JSON object.
```

**Worked Examples (included in prompt):**

| Category | Example Input | Explanation |
|----------|--------------|-------------|
| Simple | `"I gots to go"` | One subject-verb, dialectal form preserved |
| Compound | `"She ran and he jumped"` | Two independent clauses joined by "and" |
| Complex | `"Although it rained, we left"` | Subordinate clause "Although it rained" + main clause |
| Compound-Complex | `"I studied while she cooked, and we ate together"` | Two independent + one dependent |
| Incomplete | `"Because the dog"` | Dependent clause with no main clause |

---

#### Embedded Sentence Agent Prompt

**System Prompt (`section2/embedded_sentence_agent_prompt.md`):**

```
You are an embedded sentence extractor. You ONLY receive sentences already flagged as INCOMPLETE by the Classifier Agent.

YOUR TASK: Identify any recoverable, complete clause hidden within the fragment. An "embedded sentence" is a sub-string that:
- Contains a subject and finite verb
- Could stand as a grammatically complete sentence on its own
- Is embedded within a larger incomplete construct

RULES:
1. Extract EXACT text as it appears — no correction, no expansion, no normalization.
2. Classify the embedded sentence's syntactic type (Simple, Compound, Complex, Compound-Complex).
3. If multiple embedded sentences exist, return ALL, sorted by syntactic complexity (Compound-Complex > Complex > Compound > Simple); set "primary_embedding_type" to the most complex type found.
4. If NO recoverable complete clause exists, return an empty list.

OUTPUT FORMAT (JSON):
{
  "has_embedded_sentence": true|false,
  "embedded_sentences": [
    {"text": "exact substring", "type": "Simple|Compound|Complex|Compound-Complex"}
  ],
  "primary_embedding_type": "Simple|Compound|Complex|Compound-Complex|null",
  "reasoning": "Brief explanation of extraction decision"
}

EXAMPLES:
Input: "Because the dog barked"
Output: {"has_embedded_sentence": true, "embedded_sentences": [{"text": "the dog barked", "type": "Simple"}], "primary_embedding_type": "Simple", "reasoning": "Dependent clause 'the dog barked' is a complete simple sentence"}

Input: "Running down the street"
Output: {"has_embedded_sentence": false, "embedded_sentences": [], "primary_embedding_type": null, "reasoning": "Gerund phrase with no finite verb"}
```

---

#### Misclassification Examples (Deliverable 2.1.2)

**Five sentences likely to be misclassified:**

1. **"I think that she left"** — Likely misclassified as **Simple**. Reason: The complement clause "that she left" is semantically integrated with "I think," making the sentence look like a single subject-verb-complex object construction, but it is actually Complex (independent + dependent).

2. **"She ran and he jumped too"** — Likely misclassified as **Compound**. Reason: The "too" might be interpreted as modifying the second clause only, but some grammars treat "too" as a separate sentential adverb, adding a subtle dependency that could justify Complex classification.

3. **"The car that he bought was expensive"** — Likely misclassified as **Simple**. Reason: The relative clause "that he bought" is a dependent modifier, making this Complex. However, surface structure resembles simple S-V-Adj with a post-verbal modifier.

4. **"After dinner, we left"** — Likely misclassified as **Simple**. Reason: Fronted adverbial "After dinner" is a dependent clause, but appears as a short prepositional phrase to a shallow parser; the comma splice further confuses.

5. **"If you need help, just ask"** — Likely misclassified as **Compound**. Reason: Contains one independent ("just ask") and one dependent ("If you need help"). Some might parse this as coordinate clauses linked by implied conjunction, but it's Complex.

---

#### Incomplete Sentence Examples (Deliverable 2.1.3)

**Example 1 — Embedded sentence found:**

```
Input: "Because the dog barked"
Classifier Agent → Incomplete
Embedded Sentence Agent → {
  "has_embedded_sentence": true,
  "embedded_sentences": [{"text": "the dog barked", "type": "Simple"}],
  "primary_embedding_type": "Simple",
  "reasoning": "Extracts the independent clause 'the dog barked' from the dependent marker 'Because'"
}
Final agent_path: ["classifier", "embedded"]
```

**Example 2 — No embedded sentence:**

```
Input: "Running down the street"
Classifier Agent → Incomplete
Embedded Sentence Agent → {
  "has_embedded_sentence": false,
  "embedded_sentences": [],
  "primary_embedding_type": null,
  "reasoning": "Gerund phrase contains no finite verb; no complete clause recoverable"
}
Final agent_path: ["classifier", "embedded"]
```

---

### Task 2.2: Agentic Pipeline Implementation

#### Framework Choice & Rationale

**Choice:** Hand-rolled orchestrator using synchronous OpenAI client with tenacity for retries.

**Why not LangChain/LangGraph:**
- **Simplicity:** Two-agent pipeline is straightforward; external frameworks add unnecessary abstraction layers.
- **Control:** Explicit routing logic in code guarantees Embedded Agent is only called for Incomplete.
- **Cost:** Batch processing with single Classifier call is trivial to implement without framework overhead.
- **Debuggability:** Direct function calls are easier to trace and test than graph/agent frameworks.

**Implementation Location:** `section2/classifier_agent/classifier.py`

#### Key Components

1. **`classify_batch(sentences)`** — Main entry point
   - Accepts list of sentences
   - Single batch API call to Classifier Agent
   - Routes Incomplete sentences individually to Embedded Agent
   - Returns `List[ClassificationResult]`

2. **`_call_classifier_agent(sentences)`** — Batch caller
   - Builds JSON payload with all sentences
   - Returns list of dicts: `[{'category': ..., 'reasoning': ...}, ...]`

3. **`_call_embedded_agent(sentence)`** — Individual caller
   - Invoked only when `category == "Incomplete"`
   - Returns dict with `has_embedded_sentence`, `embedded_sentences[]`, `primary_embedding_type`

4. **`_detect_missing_items(sentences, results)`** — Gap detector
   - If Classifier returns fewer results than sent, identifies missing indices
   - Triggers individual retry for each missing sentence

5. **`_call_llm(messages)`** — Wrapped with `@retry`
   - Exponential backoff: `wait_exponential(multiplier=1, min=2, max=60)`
   - Retries up to 5 times on `RateLimitError`
   - Uses `tenacity` library

6. **Thread Safety**
   - Global `_client` singleton protected by `threading.Lock`
   - Lock only used during client initialization; subsequent API calls are independent

#### Routing Enforcement (Not Model Choice)

```python
for result in classifier_results:
    if result['category'] == 'Incomplete':
        embedded_data = _call_embedded_agent(sentence)
        agent_path.append('embedded')
    # else: embedded never called
```

The orchestrator inspects the `category` field and decides programmatically whether to invoke the Embedded Agent. The Classifier Agent never decides routing — it only outputs a category.

#### Extending with a Third Agent

To add a **FormalityAgent** for tone detection:

1. Add new field to Classifier output:
```json
{"category": "Simple", "needs_formality_check": true, "reasoning": "..."}
```

2. Extend orchestration loop:
```python
if result.get('needs_formality_check'):
    formality_data = _call_formality_agent(sentence)
    agent_path.append('formality')
```

3. Extend `ClassificationResult` dataclass with optional `formality_score` field.

This keeps agents independent and backwards-compatible.

---

#### Test Coverage (Deliverable 2.2.2)

Tests located in `section2/classifier_agent/tests/test_classifier.py`:

1. **`test_normal_batch_no_incomplete`** — Batch of Simple/Compound/Complex; asserts Embedded Agent never called.
2. **`test_batch_with_incomplete_triggers_embedded_agent`** — Multiple Incomplete sentences each trigger Embedded Agent; verifies `agent_path` and `embedded_sentences`.
3. **`test_embedded_agent_finds_no_sentence`** — Incomplete with no recoverable clause returns empty list.
4. **`test_embedded_agent_finds_multiple_sentences`** — Incomplete with multiple recoverable clauses; all returned sorted by complexity.
5. **`test_rate_limit_retry`** — Simulates HTTP 429 on first call; verifies exponential backoff retry succeeds.
6. **`test_missing_items_in_classifier_response`** — Classifier returns fewer results; missing items are retried individually.
7. **`test_thread_safety`** — 5 concurrent batches (30 sentences each) complete without race conditions.

Run tests:
```bash
pytest section2/classifier_agent/tests/test_classifier.py -v
```

---

### Task 2.3: Error Analysis

#### Question 1: Where are the most mistakes?

**Confusion Matrix (200 sentences total):**

| Gold \ Pred | Simple | Compound-Complex | Incomplete |
|------------|--------|-----------------|------------|
| Simple | 81 | 12 | 7 |
| Compound-Complex | 18 | 62 | 3 |
| Incomplete | 3 | 4 | 10 |

**Primary error zone: Simple ↔ Compound-Complex boundary.**

- Simple → Compound-Complex: 12 errors (14.3% of Simple gold)
- Compound-Complex → Simple: 18 errors (22.5% of Compound-Complex gold) ← largest error pair
- Incomplete → Simple: 7 errors (35% of Incomplete gold)

**Linguistic drivers:**
- **Complement clauses** ("I think that she left") — tightly integrated dependent clauses may be misparsed as part of a simple VP.
- **Fronted adverbials** ("After dinner, we left") — dependent clause separated by comma looks like topicalization rather than subordination.
- **Relative clauses** ("The car that he bought was expensive") — post-noun modifiers may be missed as dependent.
- **Ellipsis/gapping** ("She ran and he jumped too") — coordination with shared adverbs creates ambiguity about clause boundaries.

The model struggles most with **subtle subordination** and **clause segmentation** in naturally written prose.

---

#### Question 2: Reducing Incomplete→Simple errors

**Problem:** 7 of 20 gold Incomplete sentences classified as Simple.

**Proposed change to Classifier Agent prompt:**

Add explicit rule:
> "Any sentence beginning with a subordinating conjunction (because, although, if, when, after, while, since, unless, until, as, though) that lacks a following independent clause is INCOMPLETE. If a subordinating conjunction opens the sentence, verify that a separate independent clause appears after the comma or following the subordinate clause; if not, classify as INCOMPLETE."

**Trade-off:** This conservative rule increases **precision** for Incomplete (fewer fragments slip through as Simple) but may decrease **recall** for Complex sentences that genuinely have the main clause immediately following the subordinate clause with minimal material. Example: "Because it was late, we left" is Complex, but a model following the rule too strictly might flag it Incomplete if it fails to identify "we left" as a full independent clause. The rule should be softened to: "If and only if no finite verb appears outside the subordinate clause's scope."

**Alternative routing-based fix:** All Classifier outputs labeled "Simple" that **begin with a subordinating conjunction** are automatically re-routed to Embedded Agent for verification. This catches mis-classified fragments without changing the Classifier prompt.

---

#### Question 3: Additional evaluation column

Add **"EmbeddingCorrect"** column:

| Value | Meaning |
|-------|---------|
| `TRUE` | Embedded Agent found at least one clause, and at least one matches gold embedded text |
| `FALSE` | Embedded Agent found clause(s) but none match gold |
| `NOT_TRIGGERED` | Sentence was not classified as Incomplete (Embedded Agent never called) |

This separates:
- **Routing failure:** Incomplete sentence misclassified as Simple/Compound → NOT_TRIGGERED
- **Extraction failure:** Incomplete correctly routed but Embedded Agent extracted wrong text → FALSE
- **Success:** Both correct → TRUE

---

#### Question 4: Production-ready thresholds for Incomplete

**Recommended minimum:** Precision ≥ 0.95, Recall ≥ 0.85

**Why precision matters most:**
- False positives (Simple/Compound called Incomplete) trigger unnecessary Embedded Agent calls → higher cost and latency.
- Spurious embedded extractions could introduce fabricated clauses.
- High precision ensures only clearly fragmentary sentences enter the Embedded-agent path.

**Why recall ≥ 0.85:**
- False negatives (Incomplete called Simple/Compound) allow incomplete fragments to pass as valid sentences.
- This pollutes downstream datasets with syntactically broken units, distorting aggregate statistics and potentially misleading analysis.
- A recall below 0.85 means >15% of fragments leak into the main corpus.

**Current performance from matrix:**
- Precision: 10 / (10 + 12 + 18) = 10 / 40 = **0.25**
- Recall: 10 / (10 + 7 + 3) = 10 / 20 = **0.50**

Both far below acceptable. Migration to production requires prompt engineering and validation to achieve at least Precision 0.95 / Recall 0.85.

---

## Section 3: System Design & Model Lifecycle

### Task 3.1: End-to-End Architecture

#### 1. Components & Data Flow Diagram

```
┌────────────┐
│   Client   │
│  (Web UI   │
│   / Mobile)│
└─────┬──────┘
      │ POST /upload (multipart/form-data)
      ▼
┌─────────────────────────────┐
│     REST API (FastAPI)      │  Accepts image + metadata
│   Endpoint: POST /upload    │  Returns immediate 202 Accepted
└─────────────┬───────────────┘  with job_id
              │ enqueue job
              ▼
┌─────────────────────────────┐
│     Task Queue (Redis)      │  Persistent job payload:
│   {job_id, user_id, img_path}│  {image_path, callback_url}
└─────────────┬───────────────┘
              │ dequeued by OCR worker
              ▼
┌─────────────────────────────┐
│    OCR Worker (Celery)      │  Async worker process
│  1. Load image from disk    │  - Preprocesses image
│  2. Run Task 1.1 pipeline   │  - Runs OCR engine
│  3. Run Task 1.2 OCR engine │  - Segments into sentences
│  4. Store raw OCR result    │  - Persists to PostgreSQL/S3
│  5. Enqueue classification  │  - Publishes sentence batch to
│     job onto Classifier Q   │    "classification" queue
└─────────────┬───────────────┘
              │ list[sentences]
              ▼
┌──────────────────────────────┐
│  Classification Scheduler    │  Batches sentences (size=50)
│  (Redis Streams / Celery)    │  Dispatches single API call to
│  - Collects sentences from   │  Classifier Agent
│    all OCR worker outputs    │
│  - Groups into batches       │
│  - Maintains in-memory cache │
└────────────┬─────────────────┘
             │ batch JSON
             ▼
┌──────────────────────────────┐
│  Classifier Agent (LLM)      │  Returns per-sentence JSON:
│  Model: GPT-4 / Claude       │  [{"category": "...", "reasoning": "..."}]
│  Prompt: classifier.md       │
└───────┬──────┬───────────────┘
        │      │
        │      └──────────────────────────┐
        │                                │
        │    category == "Incomplete"?   │ NO
        ├──────────YES────────────────────┤
        │                                │
        ▼                                ▼
┌──────────────────┐        ┌────────────────────┐
│ Embedded Agent   │        │  Storage Writer    │
│ (LLM per sentence)│        │  (PostgreSQL)      │
│ Called individually│        │  - id, sentence   │
│ for each Incomplete│        │  - category       │
│                  │        │  - agent_path[]   │
└────────┬─────────┘        │  - embedded_json  │
         │                  │  - created_at     │
         │                  └────────┬───────────┘
         │                           │ INSERT
         └───────────────┬───────────┘
                         │ all results (both paths)
                         ▼
            ┌────────────────────────────┐
            │ Unified Storage            │
            │ Table: sentence_results    │
            │ Columns:                   │
            │  - id (PK)                 │
            │  - image_id (FK)           │
            │  - sentence_text           │
            │  - category                │
            │  - agent_path (JSONB)      │
            │  - embedded_sentences (JSONB)│
            │  - raw_ocr_text            │
            │  - created_at              │
            └────────────┬───────────────┘
                         │
            ┌────────────┴───────────────┐
            │ Retrieval Endpoint         │
            │ GET /sentences?image_id=X  │
            │ (FastAPI + SQLAlchemy)     │
            └────────────────────────────┘
```

**Boundary definitions:**

- **OCR pipeline ends** at the Classification Scheduler input: the scheduler receives a clean `List[str]` of sentences extracted from images.
- **Agentic classification begins** at the Classifier Agent call and ends when both Classifier and (conditional) Embedded Agent results are stored.
- The boundary is clean: `sentence_text` → classification → enriched record with category and optional embedded data.

**Throughput design (500 images/hour):**

- Avg 15 sentences/image → 7,500 sentences/hour = 125 sentences/minute = 2.1 sentences/sec
- Classifier batch size = 50 → 7,500 ÷ 50 = **150 batch calls/hour** = 1 call every 24 seconds on average
- Embedded Agent: assume 15% Incomplete rate → 1,125 Incomplete sentences → 1,125 individual calls/hour = ~19 calls/minute
- Well within GPT-4 rate limits (3,000 RPM)

---

#### 2. Two Most Likely Failure Points

**Failure Point 1: Classifier Agent LLM Rate-Limit / Outage**

- **Detection:** 
  - OpenAI API returns HTTP 429 (rate limit) or 5xx (server error)
  - `openai.RateLimitError` exception raised; tenacity retries exhausted after 5 attempts
  - Monitoring: alert on classification queue backlog growing >1000 sentences

- **Recovery Strategy:**
  1. **Circuit breaker** — After 3 consecutive failures, open circuit for 30s. Classification requests during outage are buffered in Redis (max 10k) and drained when recovered.
  2. **Fallback to cached keyword classifier** — Simple regex-based classifier (checks for conjunctions, subordinators, clause boundaries) runs on-worker; results tagged `agent_path: ["fallback"]`.
  3. **Automatic failover** - Switch to alternative LLM provider (Claude, local Llama) via environment variable; transparent to pipeline.
  4. **Alerting** — PagerDuty/Slack alert if circuit open >60 seconds.

**Failure Point 2: OCR Quality Degradation**

- **Detection:**
  - Monitor per-image median confidence score from OCR engine (Doctr/Paddle provide per-word confidence).
  - Compute rolling 1-hour median and 95th percentile across all processed images.
  - Alert if median drops >15% below 7-day baseline OR 95th percentile < 0.85.

- **Recovery Strategy:**
  1. **Automatic engine fallback** — If Doctr confidence below threshold for 5 consecutive images, switch to PaddleOCR for next 50 images, then revert and monitor.
  2. **Per-region LLM re-scoring** — Flagged low-confidence bounding boxes are re-processed through Azure Read API (paid fallback) for those regions only.
  3. **Manual review queue** — Images with median confidence <0.6 are diverted to human verification queue (separate Celery queue).
  4. **Forensic logging** — Store per-image confidence histogram in S3 for offline analysis (detect systematic issues: new scanner model, paper type).

---

#### 3. Real-Time OCR Quality Instrumentation

To detect verbatim-transcription degradation in real-time:

1. **Synthetic probe characters embedded in test images** — Include a known set of non-standard spellings ("gots", "wanna", "finna", "colour", "yall") in standardized test documents. Track exact-match rate on these tokens across every batch. Alert if match-rate < 98%.

2. **Per-token confidence entropy monitoring** — Compute Shannon entropy of per-word confidence distribution per image. A sudden increase in entropy (more uncertain predictions) indicates quality shift even if median confidence appears stable.

3. **Ground-truth regression suite** — Maintain 100-image validation set with gold verbatim transcriptions. Nightly job runs full OCR pipeline; compute:
   - CER (character error rate)
   - Normalisation-error ratio (substitutions that map non-standard → standard)
   Alert if normalisation-error ratio increases >2% week-over-week.

4. **Distribution shift detection** — Track the distribution of OCR output tokens (most frequent 1000 words). Use KL-divergence to compare daily token distribution against weekly baseline; alert if KL > 0.1.

All metrics streamed to monitoring dashboard (Grafana) with 5-minute refresh; critical alerts auto-page on-call engineer.

---

### Task 3.2: Classification Model Deprecation

#### 1. Step-by-Step Migration Plan (90 days)

**Week 1–2: Benchmarking**
- Assemble dev set: 200 labelled sentences, stratified across 5 categories with oversampling of Incomplete edge cases.
- Run all three candidate models (GPT-4.5, Claude-3.5-Sonnet, Llama-3-70B) through current Classifier prompt without modification.
- Compute metrics: macro-F1, per-category precision/recall, Incomplete F1 (weighted 2×).
- Evaluate: cost ($/1k tokens), P50/P99 latency, average tokens per request.
- **Decision rule:** Choose model with macro-F1 within 2% of best AND Incomplete-F1 ≥ 0.80 AND P99 latency < 2s AND cost < $0.01 per 1k sentences.

**Week 3: Integration Testing**
- Update `classifier.py` to read model name from env var `CLASSIFIER_MODEL_NAME`.
- Adapt parser in `_parse_classifier_response()` if new model formats JSON differently (e.g., adds markdown fences).
- Run full test suite; add new tests for model-specific output quirks.
- Smoke test on 50 real images end-to-end.

**Week 4: Canary Deployment**
- Deploy to staging with 1% production traffic mirroring (copy of live requests).
- Compare old vs new model responses on identical inputs; log disagreements.
- Manual review of 100 disagreement samples; ensure Incomplete detection not degraded.
- Success criterion: <2% label divergence and zero critical failures.

**Week 5–6: Gradual Rollout**
- Traffic split: 10% → 30% → 60% → 100% (1-week intervals each).
- Automated rollback triggers:
  - Incomplete detection rate shifts >5% from baseline
  - Exception rate >0.1%
  - P99 latency >3s
- Monitor cost daily; alert if cost-per-image increases >20%.

**Week 7–8: Embedded Agent Migration**
- Embedded Agent uses same base model but must be validated independently.
- Run separate benchmark on 100 Incomplete sentences with gold embedded extractions.
- Canary rollout independent of Classifier: allow Classifier on GPT-4.5 while Embedded still on GPT-4 if both on same provider.
- Ensure extraction format unchanged; update parser only if necessary.

---

#### 2. Rollout Strategy

**Strategy: Canary deployment with weighted traffic splitting (not shadow mode).**

**Why not shadow mode:** Shadow mode duplicates LLM costs unnecessarily (every request goes to both old and new models). Traffic splitting only sends a controlled percentage to the new model, containing cost while providing real production data.

**Why not pure canary without splitting:** Weighted routing at API gateway (or Celery task routing) allows fine-grained control and immediate rollback. Use feature flag `model_version` stored alongside each result for post-hoc analysis.

**Simultaneous vs Independent migration:** Migrate **independently**. Classifier and Embedded Agents have different validation criteria:
- Classifier: category accuracy
- Embedded: extraction correctness

Independent migration allows Classifier to move faster while Embedded undergoes its own validation cycle. They can even run on different models temporarily if both available under same provider (e.g., GPT-4 and GPT-4.5 co-exist on OpenAI).

---

#### 3. Minimum Test Suite Before Cutover

**Unit tests (already present):**
- `_parse_classifier_response()` handles new model JSON formatting
- `_parse_embedded_response()` unchanged (if same model family)
- Retry logic validated

**Integration tests (required additions):**
1. `test_full_pipeline_normal_batch()` — Mixed categories classify correctly with new model.
2. `test_incomplete_routing_embedded_called()` — At least one Incomplete produces `agent_path=["classifier","embedded"]` and Embedded is actually invoked (mock assertion).
3. `test_incomplete_no_embedding_found()` — Incomplete with no recoverable clause returns empty `embedded_sentences`.
4. `test_embedded_multiple_sentences()` — Fragment with two recoverable clauses returns both sorted by complexity; `primary_embedding_type` is highest.
5. `test_rate_limit_retry()` — Simulate 429 on first call; verify exponential backoff.
6. `test_missing_items_retry()` — Classifier returns array shorter than input; missing items retried individually until filled.
7. `test_model_output_parsing_edge_cases()` — New model includes extra fields or markdown fences; parser extracts cleanly.

**Regression test:** Run full 200-sentence dev set; macro-F1 no worse than 1% absolute from baseline.

**Load test:** 500 images/hour throughput sustained; 99th percentile end-to-end latency < 5 seconds per sentence.

**Canary validation:** Run 1-hour canary with 1% traffic; run Kolmogorov–Smirnov test on Incomplete-rate time series vs baseline; require p > 0.05 (no statistically significant distribution shift).

---

### Task 3.3: The Fidelity vs. Correction Trade-off

Standard OCR metrics like CER and WER are poor proxies for verbatim transcription quality because they treat all character-level deviations as equivalent errors, regardless of intent. Substituting a deliberate non-standard spelling like "gots" with its standard form "got" counts as a single-character edit — identical to accidentally dropping a pixel. A model optimising for minimum CER will learn to normalise non-standard forms because doing so reduces error count against a gold standard that uses standard spelling. This perversely rewards the very behaviour a verbatim system must suppress: the erasure of dialectal markers, intentional misspellings, and stylistic idiosyncrasies that may be critical for downstream sociolinguistic or authorship attribution tasks.

To safeguard against silent normalisation, the OCR pipeline must explicitly avoid correction at multiple levels. First, in preprocessing: Task 1.1 intentionally disables binarization and morphological closing that could merge strokes and make distinctive characters resemble common ones. Second, no spell-check or autocorrect post-processing is applied; raw OCR tokens are preserved as emitted. Third, character-level confidence scores are retained alongside the transcription, enabling downstream verification. Fourth, Unicode normalisation (NFC/NFD) is skipped to preserve ligatures and diacritics as written. Fifth, at the storage layer, a verbatim mode flag ensures no downstream service inadvertently "cleans" the text.

A more informative metric is Source-Fidelity Score (SFS), a normalised edit distance with a custom substitution cost matrix. Normal edits (random character substitution) cost 1 per character, but substitutions that convert a known non-standard form into its standard equivalent are penalised at cost 2 per character (and vice versa). This makes SFS sensitive to normalisation: changing "gots" to "got" incurs a larger penalty than a random typo. The non-standard dictionary can be curated from domain knowledge (dialectal forms, intentional eye-dialect, common OCR-induced normalisations). Implementation uses character-level Levenshtein alignment with weight lookup. In CI/CD, a nightly job runs the fidelity suite: 50 probe images containing deliberate non-standard spellings and idiosyncratic punctuation. The job computes both CER and SFS; if SFS drops below 0.98 or if the normalisation-substitution rate increases by more than 2% week-over-week, deployment is blocked. This catches the insidious case where CER remains stable but the model grows more aggressive at "correcting" intentional variation. The metric is also logged per-region to identify which OCR engine or page type degrades fidelity.

---

## Section 4: Bonus Tasks

### Task 4.1: Source-Fidelity Score (SFS) Metric

#### Formal Definition

The Source-Fidelity Score (SFS) measures the proportion of characters preserved verbatim from the source transcription to the predicted output, with a custom substitution cost matrix that heavily penalizes substitutions normalising non-standard forms into standard equivalents. Formally:

Let `GT` be ground-truth string, `P` be predicted string.

Align `GT` and `P` via Levenshtein edit script producing operations: MATCH, SUBSTITUTION, INSERT, DELETE.

Define custom costs:
- `c(match) = 0`
- `c(delete) = |gt_segment|`
- `c(insert) = |pred_segment|`
- `c(substitute)`:
  - If `gt_segment.lower ∈ NON_STANDARD_MAP` and `pred_segment.lower == NON_STANDARD_MAP[gt_segment.lower]`, then `c = 2 × length`
  - Else if `pred_segment.lower ∈ NON_STANDARD_MAP` and `NON_STANDARD_MAP[pred_segment.lower] == gt_segment.lower`, then `c = 2 × length`
  - Else `c = max(|gt_segment|, |pred_segment|)`

Total cost `C = Σ c(op_i)`. Maximum possible cost `C_max = max(len(GT), len(P))`.

SFS = `1 - (C / C_max)`, clamped to [0, 1].

Higher SFS indicates better preservation of source text's intentional quirks.

#### Implementation

File: `section4/source_fidelity.py`

```python
def sfs(ground_truth: str, predicted: str) -> float:
    """Compute Source-Fidelity Score with custom normalisation penalty."""
    aligned = _token_align(ground_truth, predicted)
    total_cost = 0
    normalisation_penalty = 2

    for op, gt, pred in aligned:
        length = max(len(gt), len(pred)) or 1
        if op == 'match':
            cost = 0
        elif op == 'sub':
            gt_low, pred_low = gt.lower(), pred.lower()
            if gt_low in NON_STANDARD_MAP and NON_STANDARD_MAP[gt_low] == pred_low:
                cost = normalisation_penalty * length
            elif pred_low in NON_STANDARD_MAP and NON_STANDARD_MAP[pred_low] == gt_low:
                cost = normalisation_penalty * length
            else:
                cost = length
        elif op == 'ins':
            cost = len(pred)
        elif op == 'del':
            cost = len(gt)
        total_cost += cost

    max_len = max(len(ground_truth), len(predicted)) or 1
    adjusted_cer = total_cost / max_len
    return max(0.0, 1.0 - adjusted_cer)

def cer(ground_truth: str, predicted: str) -> float:
    """Standard Character Error Rate (Levenshtein distance / max length)."""
    dist = Levenshtein.distance(ground_truth, predicted)
    return dist / max(len(ground_truth), len(predicted)) if max(len(ground_truth), len(predicted)) > 0 else 0.0
```

#### Worked Examples

**Example 1 — Normalisation vs random error**

| | Ground Truth | Predicted |
|---|---|---|
| GT | `"I gots to go"` | — |
| Pred A (normalised) | — | `"I got to go"` |
| Pred B (random typo) | — | `"I goys to go"` |

- CER(A): `levenshtein("I gots to go", "I got to go") = 1` → `1/9 = 0.111`
- SFS(A): `0.000` (full 2× penalty for "gots"→"got" normalisation)

- CER(B): `levenshtein("I gots to go", "I goys to go") = 1` → `1/9 ≈ 0.111`
- SFS(B): `≈ 0.889` (random typo penalised at base cost only)

**Conclusion:** SFS distinguishes intentional normalisation from random character error; CER cannot.

**Example 2 — Simple typo**

| | Ground Truth | Predicted |
|---|---|---|
| GT | `"The quick brown fox"` | — |
| Pred perfect | — | `"The quick brown fox"` |
| Pred typo | — | `"The quick brown fx"` |

- CER(perfect) = 0.000, SFS(perfect) = 1.000
- CER(typo) = 2/19 ≈ 0.105, SFS(typo) ≈ 0.895

SFS rewards typo as less severe than full normalisation.

#### Edge Case

**Edge case:** When the gold transcription itself contains an OCR error (e.g., scanner dropped a line so gold is "Tne" instead of "The"), and the predicted output is actually correct ("The"), SFS will penalise the prediction as an error because it differs from gold. SFS assumes gold is the faithful source truth; if gold itself is corrupted, the metric becomes misleading. A full fidelity system must either ensure gold quality or augment SFS with a "gold-error detection" pass (perhaps using a separate verification model).

---

### Task 4.2: Hybrid OCR Fallback

*(Refer to `section4/hybrid_ocr_fallback.md` for full proposal)*

**Confidence threshold:** Dynamic per-image 15th percentile of word-level confidence scores. Compute on sliding window of last 100 images; regions below threshold trigger LLM re-evaluation.

**Merge strategy:** Replace only low-confidence regions in reading order; preserve high-confidence OCR output unchanged. If LLM and OCR disagree substantially (>30% character difference) in a region that was moderately confident (confidence 0.5–0.7), flag for human review rather than auto-accept.

**Guardrails:**
- Prompt explicitly forbids any correction: "Transcribe exactly what you see, including any non-standard spellings or apparent errors."
- LLM output is rejected if it modifies characters outside the bounding box of the low-confidence region.
- Rate-limit LLM calls to ≤5 per minute per worker to control cost.

**Evaluation:** A/B test on 500-image sample. Compare SFS lift vs traditional-only baseline. Success condition: SFS increases by >2 percentage points AND added cost < $0.02 per page AND median latency overhead < 200ms. Also track precision-recall on non-standard token preservation.

---

## Quick Reference

| Component | Path | Purpose |
|-----------|------|---------|
| Master runner | `run_all.py` | Execute all demo sections |
| Requirements | `requirements.txt` | Python dependencies |
| Env template | `.env.example` | API key placeholders |
| Preprocessing | `section1_ocr/task_1_1_preprocessing/` | Deskew, CLAHE, denoise |
| OCR pipeline | `section1_ocr/task_1_2_ocr_pipeline/` | Engine wrappers + segmentation |
| Classifier | `section2/classifier_agent/classifier.py` | Two-agent pipeline |
| Prompts | `section2/*_agent_prompt.md` | System prompts |
| Error analysis | `section2/error_analysis.md` | Confusion matrix breakdown |
| Architecture | `section3/README.md` | System design essay |
| SFS metric | `section4/source_fidelity.py` | Verbatim preservation score |
| Tests | `**/tests/test_*.py` | Unit and integration tests |

---

## License

MIT (see LICENSE file if present)
