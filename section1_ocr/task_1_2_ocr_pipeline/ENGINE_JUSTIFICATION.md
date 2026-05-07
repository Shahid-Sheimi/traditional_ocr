# OCR Engine Choice Justification

**Selected engine: Doctr (db_resnet50 + PARSeq)**

Doctr combines a detection backbone (DB-ResNet50) with a recognition head (PARSeq, a parallel autoregressive sequence decoder). PARSeq has demonstrated state-of-the-art accuracy on public benchmarks (IAM, RIMES) for both printed and handwritten text. Its parallel decoding architecture handles variable-length words robustly, which is critical for cursive handwriting where characters may connect.

**Why Doctr over alternatives:**
- **vs Tesseract**: Tesseract's legacy LSTM-based recogniser struggles with highly irregular handwriting and often requires extensive language-model post-processing. Doctr's transformer-based recogniser is more tolerant of stroke anomalies.
- **vs EasyOCR**: EasyOCR uses a CRAFT text detector + CRNN recogniser; it performs well on scene text but is tuned for natural images rather than scanned documents. Doctr is document-focused and yields cleaner line segmentation for scanned forms.
- **vs PaddleOCR**: PaddleOCR is comparable in accuracy but introduces a heavier dependency chain and GPU-specific optimisations that complicate deployment. Doctr's lighter footprint and pure PyTorch implementation simplify containerisation.

For verbatim transcription (preserving non-standard spellings), we need a high-recall engine that captures raw glyphs accurately. Doctr's per-character confidence outputs also enable low-confidence flagging without additional post-processing.

**Fallback strategy**: The pipeline can optionally switch to PaddleOCR or Azure Computer Vision if Doctr fails (e.g., unsupported image format, runtime errors), but Doctr remains the primary.