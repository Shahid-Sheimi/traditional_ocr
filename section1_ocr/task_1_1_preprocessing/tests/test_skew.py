"""Tests for skew correction."""
import numpy as np
import cv2

def test_deskew():
    """Test deskewing step."""
    from section1_ocr.task_1_1_preprocessing.steps.deskew import deskew
    img = np.ones((100, 100), dtype=np.uint8) * 255
    # Add horizontal line
    img[50, :] = 0
    result = deskew(img)
    assert result.shape == img.shape