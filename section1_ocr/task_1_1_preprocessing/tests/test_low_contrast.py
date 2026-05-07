"""Tests for low contrast enhancement."""
import numpy as np

def test_contrast():
    """Test contrast enhancement."""
    from section1_ocr.task_1_1_preprocessing.steps.contrast import enhance_contrast
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = enhance_contrast(img)
    assert result.shape == img.shape