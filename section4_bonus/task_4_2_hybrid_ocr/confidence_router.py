"""Route based on confidence scores."""
from fallback_llm import llm_fallback

def route_by_confidence(results: list[tuple], image) -> str:
    best_result = max(results, key=lambda x: x[1])
    text, confidence = best_result
    if confidence < 0.7:
        return llm_fallback(image)
    return text