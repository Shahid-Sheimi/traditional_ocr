"""Tests for metadata handling."""
import numpy as np
import cv2

def test_segmentation():
    """Test segmentation step."""
    from section1_ocr.task_1_1_preprocessing.steps.segmentation import segment
    img = np.ones((100, 100), dtype=np.uint8) * 255
    # Draw some text-like structures
    cv2.putText(img, "A", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.putText(img, "B", (60, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    result = segment(img)
    assert isinstance(result, list)