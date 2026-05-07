"""Merge results from multiple OCR engines."""

def merge_results(results: list[tuple[str, float]]) -> str:
    texts = [r[0] for r in results]
    confidences = [r[1] for r in results]
    weighted_text = max(texts, key=lambda t: sum(c for c, _ in results if _ == next(i for i in confidences if texts[confidences.index(i)] == t)))
    return weighted_text