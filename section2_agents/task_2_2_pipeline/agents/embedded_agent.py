"""Embedded agent for sentence-level classification."""
from .classifier_agent import classify_text

def classify_sentence(text: str) -> dict:
    return classify_text(text)