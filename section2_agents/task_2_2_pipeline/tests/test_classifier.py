"""Tests for classification pipeline."""
import pytest

def test_classify_text():
    from section2_agents.task_2_2_pipeline.agents.classifier_agent import classify_text
    result = classify_text("The stock market rallied")
    assert result["label"] == "NEWS"

def test_route_to_agent():
    from section2_agents.task_2_2_pipeline.agents.router import route_to_agent
    result = route_to_agent("short text")
    assert "label" in result