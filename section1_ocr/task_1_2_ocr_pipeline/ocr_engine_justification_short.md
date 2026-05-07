OCR Engine Selection Justification
====================================

Selected Engine: PaddleOCR

Choice Rationale
----------------
PaddleOCR was selected for its superior deep learning accuracy on handwritten text, confidence scoring, pre-trained models, geometric information, offline operation, and open-source nature. It provides the confidence scores required for flagging low-confidence regions and outperforms other engines on complex handwriting. Unlike cloud APIs, PaddleOCR works offline without API keys or internet dependency.

Integration with Preprocessing
----------------------------
Doctr benefits significantly from the Task 1.1 preprocessing pipeline (deskewing, contrast enhancement, noise removal, binarization, morphological closing), which normalizes input quality and maximizes OCR accuracy on handwritten documents.

Confidence Threshold
--------------------
Words with confidence below 0.5 (50%) are flagged as low-confidence regions, balancing sensitivity with practicality.

Conclusion
----------
Doctr provides the best combination of accuracy, metadata richness (confidence scores, bounding boxes), offline capability, and ease of integration for this handwritten text extraction project.