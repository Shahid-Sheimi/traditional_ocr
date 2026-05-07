"""
PaddleOCR Engine - Uses preprocessing from Task 1.1
"""
from typing import List, Dict, Tuple

from paddleocr import PaddleOCR

from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image


# Global PaddleOCR instance (lazy-loaded)
_ocr_engine = None


def _get_ocr_engine():
    """Get or create PaddleOCR instance."""
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=False,  # Set to True if GPU available
            show_log=False
        )
    return _ocr_engine


def extract_text_and_sentences(
    image_path: str,
    confidence_threshold: float = 0.5,
    remove_metadata: bool = True
) -> Tuple[str, List[str], List[Dict]]:
    """
    Extract text using PaddleOCR with preprocessing.
    
    Args:
        image_path: Path to input image
        confidence_threshold: Minimum confidence for word detection (0-1)
        remove_metadata: If True, filter out page metadata
        
    Returns:
        Tuple of (raw_text, sentences, low_confidence_regions)
    """
    # Preprocess image using Task 1.1 pipeline
    processed = preprocess_image(image_path)
    
    # Run PaddleOCR directly on numpy array
    ocr = _get_ocr_engine()
    result = ocr.ocr(processed, cls=True)
    
    # Parse results
    lines = []
    low_conf = []
    
    if result and result[0]:
        for line_info in result[0]:
            # line_info format: [[[points]], (text, confidence)]
            if len(line_info) >= 2:
                text = line_info[1][0]
                confidence = line_info[1][1]
                
                # Extract bounding box geometry
                box = line_info[0]
                if len(box) >= 4:
                    x_coords = [p[0] for p in box]
                    y_coords = [p[1] for p in box]
                    geometry = {
                        "x1": float(min(x_coords)),
                        "y1": float(min(y_coords)),
                        "x2": float(max(x_coords)),
                        "y2": float(max(y_coords))
                    }
                else:
                    geometry = {}
                
                lines.append(text)
                
                if confidence < confidence_threshold:
                    low_conf.append({
                        "text": text,
                        "confidence": float(confidence),
                        "geometry": geometry
                    })
    
    # Combine all lines
    raw_text = " ".join(lines)
    
    # Basic text cleaning
    raw_text = _clean_text(raw_text)
    
    # Sentence segmentation
    sentences = _segment_into_sentences(raw_text)
    
    # Filter metadata if requested
    if remove_metadata:
        sentences = [s for s in sentences if not _is_likely_metadata(s)]
    
    return raw_text, sentences, low_conf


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