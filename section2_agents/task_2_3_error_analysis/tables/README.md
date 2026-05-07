# System Design Notes

## Architecture Overview

```
Input Image → Preprocessing → OCR → Classification → Output
```

## Components

1. **Preprocessing**: Denoise, deskew, threshold, segment
2. **OCR**: Multi-engine extraction with confidence scoring
3. **Classification**: Agent-based routing and classification
4. **Evaluation**: CER, WER, F1 metrics