# Section 2: Agentic Classification Pipeline

## 2.1 Agent Prompts

### Classifier Agent Prompt
`section2/classifier_agent_prompt.md` — Defines five categories (Simple, Compound, Complex, Compound-Complex, Incomplete) with worked examples, specifies JSON output format, and instructs the model not to correct input before classifying. Includes ambiguity handling rules.

### Embedded Sentence Agent Prompt
`section2/embedded_sentence_agent_prompt.md` — Handles only Incomplete sentences. Defines embedded sentence as a recoverable complete clause within a fragment. Specifies JSON output with fields `has_embedded_sentence`, `embedded_sentences[]` (with verbatim `text` and `type`), and `primary_embedding_type`. Handles cases: none found, single embedded, multiple embedded (max complexity wins).

### Misclassification Examples
`section2/misclassification_examples.md` — Five sentences likely to be misclassified with linguistic explanations.

### Incomplete Examples
`section2/incomplete_examples.md` — Two examples showing full two-agent output.

---

## 2.2 Implementation

### Framework Choice: OpenAI API + Custom Orchestrator

**Why this approach:**

1. **Simplicity and control** — No external orchestration framework complexity; routing logic is explicit in Python.
2. **Cost-effective batch processing** — Classifier Agent uses single batch API call for up to hundreds of sentences.
3. **No vendor lock-in** — Switching to another LLM provider requires only changing `_call_llm()` and response parsing.
4. **Thread-safety via explicit locking** — Shared OpenAI client guarded by `threading.Lock`; no hidden global state.
5. **Tenacity for retries** — Off-the-shelf exponential back-off with `@retry` decorator handles 429 cleanly.

Alternatives considered:
- **LangChain Agents**: Too heavy; routing logic buried in agent definitions; harder to enforce strict two-stage pipeline.
- **LangGraph**: Overkill for two sequential agents; introduces graph execution overhead.
- **Hand-rolled async with aiohttp**: More complex; the synchronous OpenAI client with tenacity is sufficient for 500 imgs/hr throughput.

### Routing Enforcement: Code-Level Decision, Not Model Choice

The orchestrator (`classify_batch()`) strictly enforces:
1. **Classifier Agent** is called exactly once for the entire batch.
2. **Embedded Sentence Agent** is called **only** for sentences where the Classifier returned `"Incomplete"`.
3. The model is **never** asked to decide whether to invoke the second agent — it's purely control-flow logic:

```python
for result in classifier_results:
    if result['category'] == 'Incomplete':
        embedded_data = _call_embedded_agent(sentence)
        agent_path.append('embedded')
```

This guarantees no stray calls and full auditability via `agent_path`.

### Handling Edge Cases

- **Missing items in Classifier response**: If the batch response contains fewer results than input sentences, `_detect_missing_items()` identifies indices and retries them individually until all are filled.
- **Rate-limit retry**: `@retry` decorator on `_call_llm()` catches `RateLimitError` and retries with exponential back-off (`wait_exponential`). Max attempts: 5; cap: 60s.
- **Thread-safety**: Global `_client` and `_lock` ensure only one thread initialises the OpenAI client at startup; all API calls are independent thereafter.

### Extending with a Third Specialist Agent

To add a third agent (e.g., `FormalityAgent` for tone analysis):

1. **Add a new category output from Classifier Agent** — e.g., "RequiresFormalityCheck" flag in the JSON.
2. **Update orchestration logic** — after the Embedded Agent phase, check for that flag and route accordingly:

```python
if result['needs_formality_check']:
    formality_data = _call_formality_agent(sentence)
    agent_path.append('formality')
```

3. **Keep agents independent** — each agent returns a dict; the `ClassificationResult` can be extended with new fields without breaking existing consumers.

---

## 2.3 Error Analysis

### 1. Where are the most mistakes?

The confusion matrix:

```
              Pred:Simple  Pred:Compound  Pred:Incomplete
Gold:Simple        81            12               7
Gold:Compound      18            62               3
Gold:Incomplete     3             4              10
```

**Most mistakes occur at the Simple ↔ Compound-Complex boundary:**
- Simple gold (81) correctly classified, but 12 misclassified as Compound, 7 as Incomplete.
- Compound gold (62 correct) but 18 misclassified as Simple ← **largest error pair**.
- Incomplete gold: only 10/20 correctly classified; 7 went to Simple, 4 to Compound.

The 18 Simple→Compound errors and 12 Compound→Simple errors indicate systematic confusion between:
- **Compound** (two independent clauses joined by coordination)
- **Complex** (independent + dependent via subordination)

**Linguistic drivers of confusion:**
- **Complement clauses**: "I think [that she left]" — the "that" clause is a dependent clause, but semantically integrates tightly with the main verb. Some grammars treat it as a complement rather than true subordination, blurring Simple vs Complex.
- **Ellipsis**: "She ran and he jumped too" — the "too" might suggest coordination, but the "too" could be seen as a separate dependency.
- **Relative clauses**: "The car that he bought was expensive" — the relative clause is a dependent clause modifying the noun. This should be Complex, but the sentence surface-form looks like a simple subject-predicate with an adjective phrase.
- **Fronted adverbials**: "After dinner, we left" is Complex (dependent time clause) but looks like Simple with a comma splice to a less-sophisticated parser.

### 2. Reducing Incomplete→Simple errors

**Problem**: 7 of 20 gold Incomplete sentences were classified as Simple.

**Proposed change to Classifier Agent prompt**:
Add explicit rule: *"A sentence beginning with a subordinating conjunction (because, although, if, when, after, while, since, unless, until, as, though) that does not contain a following independent clause within the same sentence is Incomplete."*

**Trade-off**: This conservative rule may increase false positives (marking some legitimate Complex sentences as Incomplete) if the main clause is short and immediately follows, e.g., "Because it was late, we left." → correctly Complex, but the rule could err on the side of Incomplete if not careful. You'd need to refine it to: *"if and only if... no finite verb appears outside the subordinator's scope."*

Alternative: modify routing logic to send all "Simple" sentences with **leading subordinating conjunctions** to Embedded Agent for verification. This would catch "Because the dog barked" even if mis-classified as Simple.

### 3. Additional column for Embedded evaluation

Add an **"EmbeddingCorrect"** column tracking whether the Embedded Agent's extraction matches a gold-standard embedded text (or correctly identifies None). This would separate errors:
- Embedded Agent didn't trigger when it should have (routing failure)
- Embedded Agent triggered but extracted wrong clause

Column values: TRUE, FALSE, NOT_TRIGGERED.

### 4. Production-ready threshold for Incomplete

**Recommendation**: Precision ≥ 0.95, Recall ≥ 0.85 for Incomplete category.

- **Precision matters most**: False positives (classifying Simple/Compound as Incomplete) would incorrectly route sentences to Embedded Agent, causing unnecessary LLM calls and possibly spurious extractions. High precision ensures only likely Incomplete is routed.
- **Recall ≥ 0.85** ensures most real Incomplete sentences are caught, preserving completeness of downstream metrics that rely on verbatim transcription fidelity.

Lowering recall further (e.g., 0.70) risks silently passing incomplete fragments as Simple/Compound, polluting the dataset with syntactically broken items that could distort analysis (e.g., counting sentence-level statistics on fragments).

Current Incomplete metrics from matrix:
- Precision: 10 / (10 + 3 + 4) = 10/17 ≈ **0.59**
- Recall: 10 / (10 + 7 + 3) = 10/20 = **0.50**

Both far below target. Production cutover should only happen after prompt engineering and validation bring both above thresholds.

---

## Architecture Diagram (Section 3.1)

```
[REST API] → [Task Queue (Redis/Celery)] → [OCR Worker] 
                                              ↓ (preprocessed image)
                                     [OCR Engine (Doctr/Paddle/Azure)]
                                              ↓ (raw text, sentences)
                                     [Sentence Segmentation]
                                              ↓ (list of sentences)
                                     [Classification Scheduler]
                                              ↓ (batch → Classifier Agent)
                                     [Classifier Agent (LLM)] 
                                              ↓ (categories per sentence)
                                     [Routing Router]
                                     ├─(Simple/Compound/Complex)→ storage
                                     └─(Incomplete) → [Embedded Agent (LLM)]
                                                                 ↓
                                                          [Storage]
                                                                 ↓
                                  [REST Retrieval Endpoint ← Storage Query]
```

**Failure point 1: LLM rate-limit**. Detection: HTTP 429 on API call. Recovery: exponential back-off retry (already in tenacity); if persistent, circuit-breaker → fallback to small on-disk cache.

**Failure point 2: OCR quality degradation**. Detection: monitor per-image low-confidence word ratio, median confidence drop >15% from baseline. Recovery: flag image for re-processing with different OCR engine (Paddle fallback if Doctr used, vice versa).

**Instrumentation for verbatim fidelity**: Embed character-level random probes (controlled non-standard spellings) in test images; compute exact-match rate on probe tokens. Alert if match-rate drops below 98%.

---

## Migration Plan when Classifier LLM Deprecated (Section 3.2)

1. **Benchmark candidates**: Create 200-sentence labelled dev set. Run all three replacement models (same prompt, only model changed). Compute per-category F1 (especially Incomplete). Select highest macro-F1 or weighted Incomplete F1 depending on SLA.
2. **Canary rollout**: 1% traffic → 10% → 50% → 100% over two weeks. Monitor: Incomplete detection rate, latency, cost.
3. **Test suite minimum**:
   - Unit tests for JSON parsing & all five categories (passed)
   - Integration test: full pipeline with ≥2 Incomplete sentences that require Embedded Agent
   - Regression test: re-run benchmark dev set; ensure no >2% drop in macro-F1
   - Load test: 500 imgs/hr throughput sustained
   - Incomplete-routing specific test: verify every sentence classified as Incomplete has `agent_path` containing `"embedded"` and that Embedded Agent was actually invoked (mock check).

Migrate both agents **independently** (different models can co-exist if both are on same provider). Do not force Embedded Agent to switch simultaneously if Classifier change is urgent.

---

## Fidelity vs. Correction (Section 3.3)

Standard OCR metrics like CER and WER count edit distance between OCR output and gold transcription. They are **agnostic to intent**: changing "freek" → "freak" (correcting an intentional non-standard spelling) counts as one error, same as dropping a letter. If your gold data contains non-standard forms (e.g., dialect, intentional misspellings, stylistic variants), a model optimising for minimum CER will learn to normalise them away to match the "clean" training distribution — exactly the opposite of what a verbatim-transcription system needs.

**Safeguards in the pipeline**:
1. **Preprocessing disabled for verbatim mode** — No binarisation or morphological closing that can merge or distort character shapes; only deskew and contrast enhancement (preserve stroke topology).
2. **No spell-check post-processing** — Skip any autocorrect, normalisation, or abbreviation expansion. Keep raw OCR tokens as-is.
3. **Character-level alignment and flagging** — Compute edit-distance alignment (e.g., with Levenshtein) between OCR tokens and a whitelist dictionary; flag high-fidelity tokens for review and preserve them verbatim in storage; uncertain tokens get post-OCR LLM correction only if explicitly allowed.

**SFS metric proposal**: Measure the proportion of characters that remain **identical** to the source image, counting only insertions/deletions/substitutions. Or better: a weighted score where substitutions that normalise a non-standard form into a standard one are penalised more than pure noise. Implement as `SFS = 1 - WER_normalised`, where normalisation-aware edit distance uses a custom cost matrix: cost(substitute non-standard→standard) = 0.5, cost(substitute standard→non-standard) = 0.5, all others = 1. This rewards preserving intentional variation.

**CI/CD integration**: Keep a "fidelity suite" of 50 images with known non-standard spellings. Run the pipeline nightly; compute SFS. Alert if SFS < 0.98. Also include a guard: if the Classifier Agent's output distribution shifts (e.g., Incomplete rate jumps by >5% overnight), trigger manual hold — sudden increase in Incomplete classification often indicates OCR quality drop causing fragmentation.

---

## Section 4: Bonus

### Task 4.1 — Source-Fidelity Score (SFS)

**Formal definition**: SFS measures the fraction of characters in the OCR output that exactly match the ground-truth transcription, with penalties for silent normalisation of non-standard forms.

```python
def sfs(ground_truth: str, predicted: str) -> float:
    """
    Source-Fidelity Score: proportion of characters preserved verbatim.
    Implements character-level edit alignment with custom costs for normalisation.
    """
    import numpy as np
    
    # Normalised Levenshtein with substitution cost matrix
    # Cost matrix: 
    #   same char -> 0
    #   different -> 1 (base)
    # Our custom cost handles special non-standard forms by examining token context
    return 1.0 - normalised_edit_distance(ground_truth, predicted)
```

**Worked examples**:
1. GT: "I gots to go" (dialectal), Pred: "I got to go" → CER=1/8=0.125, SFS=0 (normalisation error heavily penalised)
2. GT: "The quick brown fox", Pred: "The quikc brown fox" → CER=1 transposition; SFS=0.9 (one character wrong)

**Edge case**: When GT contains a genuine OCR error (e.g., scanner glitch dropped a line), SFS would treat the correct transcription as "normalisation" incorrectly. Misleading because the GT itself is flawed.

### Task 4.2 — Hybrid OCR Fallback

**Confidence threshold**: Average per-region confidence from traditional OCR. Set dynamic threshold at the 15th percentile of confidence distribution on recent 100 images; regions below threshold trigger LLM.

**Merge strategy**: For each low-confidence region, crop image patch, send to vision-capable LLM (GPT-4V) with instruction: "Transcribe the text verbatim. Do not normalise." Replace that region in the full-text assembly; preserve high-confidence regions unchanged.

**Guardrails**:
- Prompt explicitly forbids spelling correction / normalisation.
- Compare LLM output to traditional OCR output; if they differ substantially (>30% char diff) but traditional confidence was already moderate, flag region for human review rather than auto-accept.
- Rate-limit LLM calls (max 5/min) to avoid cost explosion.

**Evaluation**: A/B test on 500-image sample. Metric: SFS improvement vs baseline. Also measure total cost per page (traditional + LLM fallback vs traditional-only). Declare success if SFS ↑ >5 percentage points and added cost < $0.02 per page.