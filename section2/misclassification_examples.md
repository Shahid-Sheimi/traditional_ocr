# Mis-classification Examples

Five sentences likely to cause the Classifier Agent to make mistakes, with explanations:

---

## 1. "He ran and she jumped."

**Likely Mis-classification**: Simple  
**Actual**: Compound

**Why**: The sentence contains two independent clauses ("He ran" and "she jumped") joined by "and" without a comma. The absence of a comma before "and" makes it look like a single compound predicate ("ran and jumped"), but the pronoun shift ("He"/"she") indicates two separate subjects. The model may see it as a single subject performing two actions rather than two independent clauses.

---

## 2. "I know that she left."

**Likely Mis-classification**: Simple  
**Actual**: Complex

**Why**: The complement clause "that she left" is a dependent clause introduced by a complementizer. The sentence has only one finite verb in the main clause ("know") and the embedded "she left" is a separate clause. Without careful parsing, the model may treat "I know that she left" as a single simple clause because it's semantically unitary. The complementizer "that" can be omitted in English, making the clause boundary less obvious.

---

## 3. "The car that he bought was expensive."

**Likely Mis-classification**: Simple  
**Actual**: Complex

**Why**: Contains a relative clause "that he bought" which is a dependent clause modifying "car". The main clause is "The car was expensive" with the relative clause embedded. The sentence looks like a simple Subject-LinkingVerb-Adjective structure, but the relative clause adds a second verb "bought". Models may overlook the relative clause as merely an adjective phrase.

---

## 4. "Although tired, he kept working."

**Likely Mis-classification**: Simple  
**Actual**: Complex

**Why**: Fronted concessive adjunct "Although tired" is a dependent clause missing its verb (elliptical: "Although he was tired"). The comma separates it from the main clause. The sentence looks like a simple sentence with an initial adverbial phrase. The ellipsis inside the dependent clause makes it harder to recognise as a full clause structure.

---

## 5. "She said that she would leave and he agreed."

**Likely Mis-classification**: Compound-Complex  
**Actual**: Compound (or possibly Complex depending on analysis)

**Why**: Two readings:
- Reading A (Compound): "She said [that she would leave]" is one independent clause; "he agreed" is second independent clause. The "that" clause is a complement, not a dependent clause in the traditional sense — it doesn't have an independent status. So truly only 2 independent clauses joined by "and" → Compound.
- Reading B (Compound-Complex): If treating complement clause as full dependent clause, would have: Independent 1 ("She said"), Dependent ("that she would leave"), Independent 2 ("he agreed") → Compound-Complex.
The model may err on the side of Compound-Complex because there are three clauses visible. The linguistic subtlety: complement clauses are clausal arguments of a verb but don't make the host sentence Complex in most modern grammars.