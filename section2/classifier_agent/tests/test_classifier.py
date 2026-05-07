"""
Test suite for two-agent sentence classification pipeline.

Tests:
- test_normal_batch_no_incomplete: Batch with only Simple/Compound/Complex sentences; no Embedded Agent call
- test_batch_with_incomplete_triggers_embedded_agent: Multiple Incomplete sentences trigger Embedded Agent
- test_embedded_agent_finds_no_sentence: Incomplete sentence with no embedded sentence (returns empty)
- test_embedded_agent_finds_multiple_sentences: Incomplete sentence with multiple embedded clauses
- test_rate_limit_retry: Simulate 429 on first call, succeed on retry
- test_missing_items_in_classifier_response: Classifier returns fewer results; individual retry routing
- test_thread_safety: Concurrent calls do not corrupt state
"""
import pytest
import os
import time
from unittest.mock import patch, MagicMock
from openai import RateLimitError

from section2.classifier_agent.classifier import (
    classify_batch,
    classify_sentence,
    ClassificationResult,
    _call_classifier_agent,
    _call_embedded_agent,
    _detect_missing_items
)


# Test fixtures

SIMPLE_SENTENCE = "The cat sat on the mat."
COMPOUND_SENTENCE = "The cat sat on the mat, and the dog slept."
COMPLEX_SENTENCE = "The cat sat on the mat because it was tired."
COMPOUND_COMPLEX = "The cat sat on the mat, and the dog slept while it was raining."
INCOMPLETE_NO_EMBED = "Running down the street"  # gerund phrase, no embedded sentence
INCOMPLETE_WITH_EMBED = "Because the dog barked"  # dependent clause, embeds "The dog barked"
INCOMPLETE_MULTI_EMBED = "After she finished her work, but before the deadline"


# === TEST 1: Normal batch (no Incompletes) ===

def test_normal_batch_no_incomplete():
    """Batch of Simple/Compound/Complex sentences should not invoke Embedded Agent."""
    sentences = [
        SIMPLE_SENTENCE,
        COMPOUND_SENTENCE,
        COMPLEX_SENTENCE,
        COMPOUND_COMPLEX
    ]
    
    with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier, \
         patch('section2.classifier_agent.classifier._call_embedded_agent') as mock_embedded:
        
        mock_classifier.return_value = [
            {'category': 'Simple', 'reasoning': 'one clause'},
            {'category': 'Compound', 'reasoning': 'two independent'},
            {'category': 'Complex', 'reasoning': 'dependent clause'},
            {'category': 'Compound-Complex', 'reasoning': 'both types'}
        ]
        
        results = classify_batch(sentences)
        
        assert len(results) == 4
        assert results[0].category == 'Simple'
        assert results[1].category == 'Compound'
        assert results[2].category == 'Complex'
        assert results[3].category == 'Compound-Complex'
        
        # Embedded agent should never be called
        mock_embedded.assert_not_called()
        
        # Agent paths
        for r in results:
            assert r.agent_path == ['classifier']
            assert r.embedded_sentences is None


# === TEST 2: Batch with Incomplete sentences triggering Embedded Agent ===

def test_batch_with_incomplete_triggers_embedded_agent():
    """Batch containing Incomplete sentences must route each to Embedded Agent individually."""
    sentences = [
        SIMPLE_SENTENCE,
        INCOMPLETE_WITH_EMBED,
        COMPOUND_SENTENCE,
        INCOMPLETE_NO_EMBED
    ]
    
    with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier, \
         patch('section2.classifier_agent.classifier._call_embedded_agent') as mock_embedded:
        
        mock_classifier.return_value = [
            {'category': 'Simple', 'reasoning': 'one clause'},
            {'category': 'Incomplete', 'reasoning': 'fragment'},
            {'category': 'Compound', 'reasoning': 'two independent'},
            {'category': 'Incomplete', 'reasoning': 'fragment'}
        ]
        
        # Mock embedded agent responses
        def embedded_side_effect(sentence, model):
            if sentence == INCOMPLETE_WITH_EMBED:
                return {
                    'has_embedded_sentence': True,
                    'embedded_sentences': [{'text': 'the dog barked', 'type': 'Simple'}],
                    'primary_embedding_type': 'Simple',
                    'reasoning': 'test'
                }
            else:  # INCOMPLETE_NO_EMBED
                return {
                    'has_embedded_sentence': False,
                    'embedded_sentences': [],
                    'primary_embedding_type': None,
                    'reasoning': 'test'
                }
        
        mock_embedded.side_effect = embedded_side_effect
        
        results = classify_batch(sentences)
        
        assert len(results) == 4
        
        # Sentence 1 (Simple): classifier only
        assert results[0].category == 'Simple'
        assert results[0].agent_path == ['classifier']
        assert results[0].embedded_sentences is None
        
        # Sentence 2 (Incomplete WITH embed): both agents
        assert results[1].category == 'Incomplete'
        assert results[1].agent_path == ['classifier', 'embedded']
        assert results[1].embedded_sentences == [{'text': 'the dog barked', 'type': 'Simple'}]
        assert results[1].primary_embedding_type == 'Simple'
        
        # Sentence 3 (Compound): classifier only
        assert results[2].category == 'Compound'
        assert results[2].agent_path == ['classifier']
        
        # Sentence 4 (Incomplete NO embed): both agents but embedded finds nothing
        assert results[3].category == 'Incomplete'
        assert results[3].agent_path == ['classifier', 'embedded']
        assert results[3].embedded_sentences == []
        assert results[3].primary_embedding_type is None
        
        # Embedded agent called exactly twice (once per Incomplete)
        assert mock_embedded.call_count == 2


# === TEST 3: Embedded Agent finds no embedded sentence ===

def test_embedded_agent_finds_no_sentence():
    """Incomplete sentence that contains no extractable embedded sentence."""
    result = classify_sentence(INCOMPLETE_NO_EMBED)
    
    assert result.category == 'Incomplete'
    assert result.agent_path == ['classifier', 'embedded']
    assert result.embedded_sentences == []
    assert result.primary_embedding_type is None


# === TEST 4: Embedded Agent finds multiple embedded sentences ===

def test_embedded_agent_finds_multiple_sentences():
    """Incomplete sentence with more than one recoverable clause."""
    # Mock embedded response with multiple entries
    with patch('section2.classifier_agent.classifier._call_embedded_agent') as mock_embedded:
        mock_embedded.return_value = {
            'has_embedded_sentence': True,
            'embedded_sentences': [
                {'text': 'she finished her work', 'type': 'Simple'},
                {'text': 'the deadline arrived', 'type': 'Simple'}
            ],
            'primary_embedding_type': 'Simple',
            'reasoning': 'two embedded independent clauses'
        }
        
        # Mock classifier to say Incomplete
        with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier:
            mock_classifier.return_value = [
                {'category': 'Incomplete', 'reasoning': 'fragment'}
            ]
            
            result = classify_sentence("After she finished her work, but before the deadline")
            
            assert result.category == 'Incomplete'
            assert result.agent_path == ['classifier', 'embedded']
            assert len(result.embedded_sentences) == 2
            assert result.embedded_sentences[0]['text'] == 'she finished her work'
            assert result.embedded_sentences[1]['text'] == 'the deadline arrived'
            assert result.primary_embedding_type == 'Simple'


# === TEST 5: Rate-limit retry ===

def test_rate_limit_retry():
    """Simulate 429 on first call, succeed on retry (exponential back-off)."""
    with patch('section2.classifier_agent.classifier._get_client') as mock_get_client:
        # Create mock client that fails once then succeeds
        mock_client = MagicMock()
        call_count = {'count': 0}
        
        def create_chat_completion(*args, **kwargs):
            call_count['count'] += 1
            if call_count['count'] == 1:
                raise RateLimitError("rate limited", response=MagicMock(status_code=429), body=None)
            # Second call succeeds
            mock_response = MagicMock()
            mock_choice = MagicMock()
            mock_message = MagicMock()
            mock_message.content = '[{"category": "Simple", "reasoning": "test"}]'
            mock_choice.message = mock_message
            mock_response.choices = [mock_choice]
            return mock_response
        
        mock_client.chat.completions.create.side_effect = create_chat_completion
        mock_get_client.return_value = mock_client
        
        # Patch time.sleep to avoid real delay in test
        with patch('time.sleep'):
            results = classify_batch([SIMPLE_SENTENCE])
            
            assert call_count['count'] == 2  # retry happened
            assert results[0].category == 'Simple'


# === TEST 6: Missing items in Classifier Agent response ===

def test_missing_items_in_classifier_response():
    """When Classifier Agent returns fewer results than sent, retry missing items individually."""
    sentences = [SIMPLE_SENTENCE, COMPOUND_SENTENCE, COMPLEX_SENTENCE]
    
    with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier:
        # First call returns only 2 results (missing third)
        mock_classifier.return_value = [
            {'category': 'Simple', 'reasoning': 'one'},
            {'category': 'Compound', 'reasoning': 'two'}
            # Missing third sentence
        ]
        
        results = classify_batch(sentences)
        
        # Should have made additional call(s) to fill missing items
        # The second call to _call_classifier_agent should happen
        # Total calls: 1 initial batch + 1 retry for missing item
        assert mock_classifier.call_count >= 2
        
        # All three sentences should now have results
        assert len(results) == 3


# === TEST 7: Thread safety ===

def test_thread_safety():
    """Concurrent calls should not corrupt shared state."""
    import concurrent.futures
    
    sentences = [SIMPLE_SENTENCE, COMPOUND_SENTENCE, COMPLEX_SENTENCE] * 10
    
    with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier, \
         patch('section2.classifier_agent.classifier._call_embedded_agent') as mock_embedded:
        
        # Return one result per sentence in batch
        mock_classifier.return_value = [{'category': 'Simple', 'reasoning': 'test'}] * len(sentences)
        mock_embedded.return_value = {
            'has_embedded_sentence': False,
            'embedded_sentences': [],
            'primary_embedding_type': None,
            'reasoning': 'test'
        }
        
        # Run 5 concurrent batch classifications
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(classify_batch, sentences) for _ in range(5)]
            results_list = [f.result() for f in futures]
        
        # Every batch should return correct number of results
        for results in results_list:
            assert len(results) == 30
            assert all(r.category for r in results)
        
        # All calls should succeed without race conditions
        assert mock_classifier.call_count == 5


# === Additional edge case tests ===

def test_embedded_agent_called_only_for_incomplete():
    """Ensure Embedded Agent is never called for non-Incomplete categories."""
    for category_sentence, expected_category in [
        (SIMPLE_SENTENCE, 'Simple'),
        (COMPOUND_SENTENCE, 'Compound'),
        (COMPLEX_SENTENCE, 'Complex'),
        (COMPOUND_COMPLEX, 'Compound-Complex')
    ]:
        with patch('section2.classifier_agent.classifier._call_classifier_agent') as mock_classifier, \
             patch('section2.classifier_agent.classifier._call_embedded_agent') as mock_embedded:
            
            mock_classifier.return_value = [
                {'category': expected_category, 'reasoning': 'test'}
            ]
            
            result = classify_batch([category_sentence])
            
            assert result[0].category == expected_category
            assert result[0].agent_path == ['classifier']
            mock_embedded.assert_not_called()


def test_classifier_json_parsing_edge_cases():
    """Test handling of malformed or partially valid JSON responses."""
    # Test with code fences
    messy_response = '```json\n[{"category": "Simple", "reasoning": "ok"}]\n```'
    with patch('section2.classifier_agent.classifier._call_llm', return_value=messy_response):
        with patch('section2.classifier_agent.classifier._get_client'):
            results = _call_classifier_agent(['test'], model='gpt-4')
            assert len(results) == 1
            assert results[0]['category'] == 'Simple'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])