# Section 2.3: Error Analysis

**Confusion Matrix** (200 sentences total)

|               | Pred: Simple | Pred: Compound | Pred: Incomplete |
|---------------|--------------|----------------|------------------|
| **Gold: Simple**      | 81 | 12 | 7 |
| **Gold: Compound / Complex** | 18 | 62 | 3 |
| **Gold: Incomplete**  | 3  | 4  | 10 |

---

## 1. Where is the classifier making the most mistakes? What linguistic features drive confusion at Simple / Compound-Complex boundary?

**Most errors occur between Simple and Complex categories:**

- **18 Compound sentences misclassified as Simple** — the largest single error pair.
- **12 Simple sentences misclassified as Compound** — second largest.
- **3 Incomplete → Compound**, **7 Incomplete → Simple** — Incomplete sentences are frequently absorbed into Simple or Compound.

**Linguistic features causing Simple ↔ Complex confusion:**

- **Complement clauses**: "I think that she left" — contains a dependent clause ("that she left") which is an argument of the verb, not adverbial. The sentence surface structure is just subject-verb-complement; many parsers treat this as a Simple sentence because there's no semantic clause separation. Distinguishing requires recognising the complementizer "that" introduces a separate clause.
- **Relative clauses**: "The car that he bought was expensive" — the relative clause "that he bought" is a dependent clause inside the subject noun phrase. The main clause "The car was expensive" is Simple; but the full sentence contains a second verb (bought) and should be Complex. The relative clause can look like an adjective phrase to a less-sophisticated model.
- **Reduced relative clauses**: "The man repairing the car is my father" — no explicit "who is"; the participle phrase hides the clause boundary.
- **Fronted adverbials**: "After dinner, we left" — Complex (dependent time clause + independent), but the comma makes it look like two separate simple fragments. The model might treat "After dinner" as just a prepositional phrase, not a clause.

These features share a pattern: **a secondary clause is tightly integrated into a main clause**, making the clause boundary less salient without explicit subordinator visibility or deep syntactic parsing.

---

## 2. Reducing Incomplete → Simple errors

**Current issue**: 7 of 20 gold Incomplete sentences (35%) were classified as Simple.

**Proposed prompt change**:

Add to Classifier Agent prompt under "Ambiguity Handling":

> "If a sentence begins with a subordinating conjunction (because, although, if, when, after, while, since, unless, until, as, though) and there is no finite verb later in the sentence that forms an independent clause, classify it as Incomplete. Conversely, if the sentence contains a finite verb after the subordinator (e.g., 'Because it was late, we left'), treat it as Complex, not Incomplete."

**Trade-off**: This rule may produce **false positives** on elliptical constructions where the main clause's verb is understood but not written, such as conversational responses: "If you do." (understood "I will too"). Such elliptical fragments could be correctly interpreted as Incomplete in strict syntactic terms, but in discourse context they convey a complete thought. Overly rigid heuristic could inflate Incomplete count and break downstream statistics that expect natural conversational text. However, for strict grammatical classification (the task goal), promoting precision at Incomplete is usually worthwhile.

**Alternative routing change**: After Classifier output, send all sentences starting with a subordinating conjunction to the Embedded Agent regardless of predicted category. This catches cases where the Classifier mis-labels an Incomplete as Simple but still starts with "Because". Reduces reliance on Classifier prompt engineering; adds a small extra call cost, but the Embedded Agent is only triggered for a small fraction of sentences (estimated ~5-10% from grammar distributions).

---

## 3. Additional column for Embedded Agent evaluation

**Add: `embedding_correct` (boolean)**

The current matrix doesn't distinguish:
- Incomplete sentences that **should have triggered** Embedded Agent but didn't (routing failure)
- Incomplete sentences that triggered Embedded Agent but **extracted the wrong embedded sentence** (agent failure)

Column values:
- `TRUE` — Embedded Agent extracted a correct embedded sentence matching gold (or correctly reported none)
- `FALSE` — Embedded Agent extracted wrong sentence(s) or failed to extract when gold had one
- `NOT_TRIGGERED` — Incomplete sentence was not routed to Embedded Agent (shouldn't happen if routing is correct)

This reveals separate failure modes:
- **Routing accuracy**: % of Incomplete gold sentences where `agent_path` contains `"embedded"`
- **Embedding accuracy** (conditional on routing): `embedding_correct`/`(number of routing-triggered)`

---

## 4. Production-ready precision/recall for Incomplete

**Threshold**: **Precision ≥ 0.95, Recall ≥ 0.85**

**Justification**:

- **High Precision (≥0.95)**: False positives (non-Incomplete → Incomplete) cause unnecessary Embedded Agent calls (cost ~10× more expensive than Classifier) and risk injecting incorrect embedded text. These downstream errors propagate into corpus statistics and downstream analytics. Maintaining 95% precision keeps noise low.
- **High Recall (≥0.85)**: Missing real Incomplete sentences (false negatives) means they get classified as Simple/Compound and enter the final dataset as broken fragments. This directly violates the verbatim-fidelity requirement. At <15% miss rate, the impact on aggregate statistics is manageable.

**Current metrics**: Precision ≈ 0.59, Recall ≈ 0.50 — far below threshold. Multiple prompt iterations + few-shot examples in the Classifier prompt would be needed before considering production cutover.