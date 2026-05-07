# Fidelity vs Performance Trade-offs

High-fidelity OCR (PaddleOCR, careful preprocessing) produces better text extraction but takes longer. Fast OCR (Tesseract, minimal preprocessing) sacrifices accuracy for speed.

The hybrid approach routes low-confidence results to LLM verification, balancing both concerns. Choose based on use case: batch processing can use slower, more accurate methods; real-time needs fast methods with fallback.