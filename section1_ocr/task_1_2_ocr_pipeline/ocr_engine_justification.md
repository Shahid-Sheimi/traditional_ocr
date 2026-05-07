OCR Engine Selection Justification
====================================

Selected Engine: PaddleOCR

Choice Rationale
----------------
PaddleOCR is a state-of-the-art deep learning-based OCR system developed by
Baidu that uses advanced neural networks for text detection and recognition.
It was selected over alternatives for its superior accuracy on handwritten
text and robust performance on various document types.

1. Deep Learning Accuracy
   Doctr uses an encoder-decoder architecture with attention mechanisms 
   (db_resnet50 for detection, crnn_vgg16_bn for recognition) that is 
   specifically trained on document text. This delivers superior accuracy 
   on handwritten text, varied fonts, and complex layouts compared to 
   traditional OCR engines like Tesseract.

2. Per-Word Confidence Scoring
   Doctr provides a confidence score (0.0 to 1.0) for each recognized 
   word. This is critical for the requirement to "flag any regions where 
   the OCR engine returned low confidence — do not silently drop them." 
   Traditional OCR engines often lack this granular confidence metadata.

3. Built-in Pre-trained Models
   Doctr ships with production-ready pre-trained models that work 
   out-of-the-box without custom training. The models handle text 
   detection and recognition in a single pipeline, simplifying 
   integration compared to piecing together separate detection and 
   recognition systems.

4. Geometric Information
   Each recognized word includes bounding box coordinates in both 
   normalized and pixel space. This enables location-based filtering 
   (e.g., excluding page headers/metadata) and can support downstream 
   layout analysis.

5. Offline Operation
   Doctr runs entirely offline with no dependency on cloud APIs or 
   internet connectivity. This is a significant advantage over cloud 
   OCR services (Google Vision, Azure OCR, AWS Textract) which require 
   network access, API keys, and may incur costs or raise privacy 
   concerns with sensitive documents.

6. Open Source & Extensible
   As an MIT-licensed open-source project, Doctr can be inspected, 
   modified, and redistributed without restrictions. New models can be 
   fine-tuned on domain-specific handwriting if needed.

Comparison with Alternatives
-----------------------------

Tesseract OCR:
- Advantages: Mature, widely deployed, supports many languages.
- Disadvantages: Rule-based approach (not deep learning), lower
  accuracy on handwriting, no per-word confidence scores.
- Verdict: Not suitable for handwritten text recognition.

Doctr:
- Advantages: Good accuracy, per-word confidence, offline.
- Disadvantages: Slightly lower accuracy on handwritten text compared
  to PaddleOCR, more complex for per-word processing.
- Verdict: Viable alternative but PaddleOCR's superior handwritten
  recognition makes it preferable.

EasyOCR:
- Advantages: Easy API, supports many languages.
- Disadvantages: Lower accuracy on complex handwriting.
- Verdict: Not as accurate as PaddleOCR for this use case.

Cloud OCR APIs (Google, Azure, AWS):
- Advantages: High accuracy, minimal setup.
- Disadvantages: Require internet, API keys, costs, privacy concerns.
- Verdict: Not suitable for offline deployment.

Integration with Preprocessing Pipeline
----------------------------------------
Doctr expects relatively clean input images. The Task 1.1 preprocessing 
pipeline (deskewing, contrast enhancement, noise removal, binarization, 
morphological closing) significantly improves Doctr's accuracy by 
normalizing input quality. This synergy ensures maximum OCR accuracy 
on handwritten documents.

Confidence Threshold
--------------------
Words with confidence below 0.5 (50%) are flagged as low-confidence 
regions. This threshold balances sensitivity (catching uncertain 
recognitions) with practicality (avoiding excessive false positives). 
The threshold is configurable via the `confidence_threshold` parameter.

Conclusion
----------
PaddleOCR provides the best combination of accuracy on handwritten text,
metadata richness (confidence scores, bounding boxes), offline capability,
and ease of integration for this project. Its advanced neural network
architecture delivers superior recognition of handwritten content while
maintaining the required confidence scoring for quality assessment.
