"""
Doctr OCR Engine - Uses preprocessing from Task 1.1
"""
import cv2
import os
import tempfile
from typing import List, Dict, Tuple
import sys
import os
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../")
    )
)
from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image


def extract_text_and_sentences(
    image_path: str,
    confidence_threshold: float = 0.5,
    remove_metadata: bool = True
) -> Tuple[str, List[str], List[Dict]]:
    """
    Extract text using Doctr OCR with preprocessing.
    
    Args:
        image_path: Path to input image
        confidence_threshold: Minimum confidence for word detection (0-1)
        remove_metadata: If True, filter out page metadata
        
    Returns:
        Tuple of (raw_text, sentences, low_confidence_regions)
    """
    # Preprocess image using Task 1.1 pipeline
    processed = preprocess_image(image_path)
    
    # Convert numpy array (grayscale) to RGB numpy array (for Doctr)
    # Doctr expects RGB images. If grayscale, convert to RGB.
    if len(processed.shape) == 2:
        # Grayscale -> RGB
        processed_rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    else:
        processed_rgb = processed
    
    # Save to temp file for Doctr (it expects file paths or PIL images)
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
        cv2.imwrite(tmp.name, processed_rgb)
        doc = DocumentFile.from_images(tmp.name)
        tmp_path = tmp.name
    
    try:
        model = ocr_predictor(
            det_arch="db_resnet50",
            reco_arch="parseq",
            pretrained=True
        )
        result = model(doc)
    finally:
        os.unlink(tmp_path)
    
    # Extract text and confidence
    raw_lines = []
    low_conf = []
    
    for page in result.pages:
        for block in page.blocks:
            for line in block.lines:
                words = []
                for w in line.words:
                    words.append(w.value)
                    if w.confidence < confidence_threshold:
                        low_conf.append({
                            "text": w.value,
                            "confidence": float(w.confidence),
                            "geometry": {
                                "x1": float(w.geometry[0][0]),
                                "y1": float(w.geometry[0][1]),
                                "x2": float(w.geometry[1][0]),
                                "y2": float(w.geometry[1][1])
                            }
                        })
                line_text = " ".join(words)
                if line_text:
                    raw_lines.append(line_text)
    
    text = " ".join(raw_lines)
    
    # Basic text cleaning
    text = _clean_text(text)
    
    # Sentence segmentation
    sentences = _segment_into_sentences(text)
    
    # Filter metadata if requested
    if remove_metadata:
        sentences = [s for s in sentences if not _is_likely_metadata(s)]
    
    return text, sentences, low_conf


def _clean_text(text: str) -> str:
    """Basic text cleaning."""
    import re
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^A-Za-z0-9.,!?\'"()\-\s]', ' ', text)
    return text.strip()


def _segment_into_sentences(text: str) -> List[str]:
    """Segment text into sentences."""
    import re
    text = re.sub(r'\s+([.,!?])', r'\1', text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 2]


def _is_likely_metadata(text: str) -> bool:
    """Check if text is likely page metadata."""
    import re
    patterns = [
        r'^\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}',
        r'^page\s*\d+',
        r'^\d{4}[\/\-]\d{2}[\/\-]\d{2}',
        r'^title',
        r'^date'
    ]
    t = text.lower().strip()
    return any(re.search(p, t) for p in patterns)


def extract_text_simple(image_path: str) -> str:
    """Simple extraction returning only text."""
    text, _, _ = extract_text_and_sentences(image_path)
    return text