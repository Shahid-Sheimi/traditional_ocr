"""Classifier agent implementation."""

def classify_text(text: str) -> dict:
    if len(text) < 5:
        return {"label": "SOCIAL", "confidence": 0.9}
    if "def " in text or "import " in text:
        return {"label": "TECHNICAL", "confidence": 0.95}
    if any(kw in text.lower() for kw in ["the stock", "government", "president"]):
        return {"label": "NEWS", "confidence": 0.85}
    if any(kw in text.lower() for kw in ["we propose", "in this paper", "abstract"]):
        return {"label": "ACADEMIC", "confidence": 0.88}
    return {"label": "OTHER", "confidence": 0.5}