"""Routing logic for agent selection."""
from .classifier_agent import classify_text
from .embedded_agent import classify_sentence

def route_to_agent(text: str) -> dict:
    if len(text.split()) > 50:
        return classify_text(text)
    return classify_sentence(text)