# Incomplete Sentence Examples

Two examples of Incomplete sentences showing how the Embedded Sentence Agent should respond.

---

## Example 1: Should Find Embedded Sentence

**Input Sentence**: "Because the dog barked"

**Classifier Agent Output**:
```json
{
  "category": "Incomplete",
  "reasoning": "Dependent clause with subordinating conjunction 'because' lacks main independent clause"
}
```

**Embedded Sentence Agent Output**:
```json
{
  "has_embedded_sentence": true,
  "embedded_sentences": [
    {
      "text": "the dog barked",
      "type": "Simple"
    }
  ],
  "primary_embedding_type": "Simple",
  "reasoning": "After removing subordinating conjunction 'Because', the remaining words form a complete independent clause 'the dog barked' with subject 'dog' and finite verb 'barked'"
}
```

---

## Example 2: Should NOT Find Embedded Sentence

**Input Sentence**: "Running down the street"

**Classifier Agent Output**:
```json
{
  "category": "Incomplete",
  "reasoning": "Present participle phrase without a finite subject-verb pair; not a complete sentence"
}
```

**Embedded Sentence Agent Output**:
```json
{
  "has_embedded_sentence": false,
  "embedded_sentences": [],
  "primary_embedding_type": null,
  "reasoning": "Gerund/participle phrase lacks a finite verb and explicit subject; no complete clause can be recovered without adding material"
}
```