"""Tests for evaluation metrics."""
import pytest

def test_cer():
    from section1_ocr.task_1_3_evaluation.metrics.cer import cer
    assert cer("hello", "hello") == 0.0
    assert cer("hello", "hallo") > 0

def test_composite():
    from section1_ocr.task_1_3_evaluation.eval import evaluate
    result = evaluate("hello world", "hello world")
    assert "cer" in result
    assert "wer" in result