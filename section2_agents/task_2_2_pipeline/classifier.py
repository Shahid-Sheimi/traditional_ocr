"""Main classifier orchestrator."""
from .agents.router import route_to_agent
from .batch_processor import process_batch
from .retry import with_retry

def classify(text: str) -> dict:
    return with_retry(route_to_agent, text)

def classify_batch(texts: list[str]) -> list[dict]:
    return [classify(t) for t in texts]