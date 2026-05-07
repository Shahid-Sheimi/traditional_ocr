"""
Two-Agent Sentence Classification Pipeline

Orchestrates:
1. Classifier Agent (batch) - categorizes sentences into 5 types
2. Embedded Sentence Agent (individual) - extracts recoverable clauses from Incomplete fragments

Key features:
- Batch processing for Classifier Agent (minimises API calls)
- Individual processing for Embedded Sentence Agent (only on Incomplete)
- Exponential back-off retry on rate-limit errors (429)
- Thread-safe implementation
- Full agent_path tracking
- Missing item detection and individual retry
"""

import os
import sys
import json
import time
import threading
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path

# Thread safety
_lock = threading.Lock()

# Load prompts
PROJECT_ROOT = Path(__file__).parent.parent
CLASSIFIER_PROMPT = (PROJECT_ROOT / 'classifier_agent_prompt.md').read_text()
EMBEDDED_PROMPT = (PROJECT_ROOT / 'embedded_sentence_agent_prompt.md').read_text()

# OpenAI client (shared, thread-safe)
from openai import OpenAI, RateLimitError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

_client = None

def _get_client():
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                api_key = os.getenv('OPENAI_API_KEY')
                if not api_key:
                    raise ValueError("OPENAI_API_KEY environment variable not set")
                _client = OpenAI(api_key=api_key)
    return _client


@dataclass
class ClassificationResult:
    """Structure for classification output."""
    sentence: str
    category: str  # Simple, Compound, Complex, Compound-Complex, Incomplete
    reasoning: str
    agent_path: List[str]  # e.g., ["classifier"] or ["classifier", "embedded"]
    embedded_sentences: Optional[List[Dict[str, Any]]] = None
    primary_embedding_type: Optional[str] = None


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=2, max=60),
    retry=retry_if_exception_type(RateLimitError),
    reraise=True
)
def _call_llm(messages: List[Dict[str, str]], model: str = "gpt-4") -> str:
    """Call LLM with retry on rate-limit errors."""
    client = _get_client()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0
    )
    return response.choices[0].message.content


def _parse_classifier_response(response_text: str) -> Dict[str, str]:
    """Parse Classifier Agent JSON response."""
    try:
        # Strip markdown code fences if present
        cleaned = response_text.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        if cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        data = json.loads(cleaned)
        return {
            'category': data.get('category', '').strip(),
            'reasoning': data.get('reasoning', '').strip()
        }
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse Classifier response as JSON: {e}\nResponse: {response_text[:200]}")


def _parse_embedded_response(response_text: str) -> Dict[str, Any]:
    """Parse Embedded Sentence Agent JSON response."""
    try:
        cleaned = response_text.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        if cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        data = json.loads(cleaned)
        return {
            'has_embedded_sentence': bool(data.get('has_embedded_sentence', False)),
            'embedded_sentences': data.get('embedded_sentences', []),
            'primary_embedding_type': data.get('primary_embedding_type'),
            'reasoning': data.get('reasoning', '')
        }
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse Embedded response as JSON: {e}\nResponse: {response_text[:200]}")


def classify_batch(
    sentences: List[str],
    classifier_model: str = "gpt-4",
    embedded_model: str = "gpt-4"
) -> List[ClassificationResult]:
    """
    Classify a batch of sentences using the two-agent pipeline.
    
    Process:
    1. Classifier Agent processes ALL sentences in one batch API call
    2. Embedded Sentence Agent is called individually ONLY for Incomplete sentences
    3. Results merged into final list
    
    Args:
        sentences: List of sentence strings to classify
        classifier_model: OpenAI model identifier for Classifier Agent
        embedded_model: OpenAI model identifier for Embedded Sentence Agent
        
    Returns:
        List of ClassificationResult objects (same order as input)
        
    Raises:
        ValueError: If parsing fails or API returns invalid response
        RateLimitError: Propagated after retries exhausted
    """
    if not sentences:
        return []
    
    # Step 1: Classifier Agent (batch)
    classifier_results = _call_classifier_agent(sentences, classifier_model)
    
    # Check for missing items
    if len(classifier_results) != len(sentences):
        missing_indices = _detect_missing_items(sentences, classifier_results)
        # Retry missing items individually
        for idx in missing_indices:
            single_result = _call_classifier_agent([sentences[idx]], classifier_model)
            if single_result:
                # Insert at correct position
                classifier_results.insert(idx, single_result[0])
    
    # Step 2: Embedded Sentence Agent (only for Incomplete)
    final_results = []
    for idx, result in enumerate(classifier_results):
        sentence = sentences[idx]
        category = result['category']
        reasoning = result['reasoning']
        agent_path = ["classifier"]
        
        embedded_data = None
        if category == "Incomplete":
            embedded_data = _call_embedded_agent(sentence, embedded_model)
            agent_path.append("embedded")
        
        final_results.append(ClassificationResult(
            sentence=sentence,
            category=category,
            reasoning=reasoning,
            agent_path=agent_path,
            embedded_sentences=embedded_data.get('embedded_sentences') if embedded_data else None,
            primary_embedding_type=embedded_data.get('primary_embedding_type') if embedded_data else None
        ))
    
    return final_results


def _call_classifier_agent(sentences: List[str], model: str) -> List[Dict[str, str]]:
    """Call Classifier Agent with batch of sentences."""
    # Build user message with sentences
    sentences_str = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    
    messages = [
        {"role": "system", "content": CLASSIFIER_PROMPT},
        {"role": "user", "content": f"Classify each sentence:\n\n{sentences_str}\n\nReturn a JSON array with one object per sentence in order."}
    ]
    
    response_text = _call_llm(messages, model=model)
    
    # Parse JSON array
    try:
        cleaned = response_text.strip()
        if cleaned.startswith('```json'):
            cleaned = cleaned[7:]
        if cleaned.startswith('```'):
            cleaned = cleaned[3:]
        if cleaned.endswith('```'):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        data = json.loads(cleaned)
        if not isinstance(data, list):
            raise ValueError("Expected JSON array")
        
        results = []
        for item in data:
            category = item.get('category', '').strip()
            reasoning = item.get('reasoning', '').strip()
            results.append({'category': category, 'reasoning': reasoning})
        
        return results
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse Classifier batch response: {e}\nResponse: {response_text[:300]}")


def _call_embedded_agent(sentence: str, model: str) -> Dict[str, Any]:
    """Call Embedded Sentence Agent for a single Incomplete sentence."""
    messages = [
        {"role": "system", "content": EMBEDDED_PROMPT},
        {"role": "user", "content": f"Sentence: {sentence}"}
    ]
    
    response_text = _call_llm(messages, model=model)
    return _parse_embedded_response(response_text)


def _detect_missing_items(
    sentences: List[str],
    results: List[Dict[str, str]]
) -> List[int]:
    """
    Identify indices where Classifier Agent returned fewer results than sent.
    Heuristic: if responses can't be positionally matched by ordering, assume gaps.
    """
    if len(results) >= len(sentences):
        return []
    
    # Simple heuristic: fewer results than inputs → assume missing at end
    # In practice, you might use sentence content matching; here we just report shortfall
    return list(range(len(results), len(sentences)))


# Convenience function
def classify_sentence(
    sentence: str,
    classifier_model: str = "gpt-4",
    embedded_model: str = "gpt-4"
) -> ClassificationResult:
    """Classify a single sentence (convenience wrapper)."""
    results = classify_batch([sentence], classifier_model, embedded_model)
    return results[0]


if __name__ == "__main__":
    # Quick demo
    test_sentences = [
        "The dog barked.",
        "She ran and he jumped.",
        "Because it was raining",
        "Although tired, he finished the race."
    ]
    
    results = classify_batch(test_sentences)
    for r in results:
        print(f"\nSentence: {r.sentence}")
        print(f"Category: {r.category}")
        print(f"Agent path: {r.agent_path}")
        if r.embedded_sentences:
            print(f"Embedded: {r.embedded_sentences}")