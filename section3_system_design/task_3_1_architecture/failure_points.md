# Failure Points

| Component | Failure Mode | Mitigation |
|-----------|-------------|------------|
| Preprocessing | Skew detection failure | Fallback to default angle |
| OCR | Low confidence | Flag and request human review |
| Classification | Ambiguous text | Use ensemble voting |
| Pipeline | Rate limiting (429) | Exponential backoff retry |