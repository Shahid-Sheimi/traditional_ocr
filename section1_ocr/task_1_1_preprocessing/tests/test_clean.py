"""Tests for clean preprocessing."""
import numpy as np
import cv2

def test_median_blur():
    """Test noise removal with median filtering."""
    from section1_ocr.task_1_1_preprocessing.steps.denoise import remove_noise
    # Create image with noise
    img = np.random.randint(0, 50, (100, 100), dtype=np.uint8)
    img[30:70, 30:70] = 255  # Add some structure
    result = remove_noise(img)
    assert result.shape == img.shape

def test_clahe_contrast():
    """Test CLAHE contrast enhancement."""
    from section1_ocr.task_1_1_preprocessing.steps.contrast import enhance_contrast
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    result = enhance_contrast(img)
    assert result.shape == img.shape
    assert result.dtype == np.uint8