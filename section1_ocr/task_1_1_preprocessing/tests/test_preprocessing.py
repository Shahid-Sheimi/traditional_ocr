"""Tests for preprocessing pipeline."""
import cv2
import numpy as np
import tempfile
import os

def test_preprocess_image():
    """Test the main preprocessing pipeline."""
    from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image
    
    # Create a test image simulating handwriting
    img = np.ones((200, 400), dtype=np.uint8) * 255
    cv2.putText(img, "TEST TEXT", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 3)
    
    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        cv2.imwrite(f.name, img)
        temp_path = f.name
    
    try:
        result = preprocess_image(temp_path)
        assert isinstance(result, np.ndarray)
        assert result.shape == img.shape
        # Result should be binary (0 or 255 values)
        assert set(np.unique(result)).issubset({0, 255})
    finally:
        os.unlink(temp_path)

def test_preprocess_handles_missing_file():
    """Test that preprocess_image raises ValueError for missing file."""
    from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image
    import pytest
    with pytest.raises(ValueError):
        preprocess_image("/nonexistent/path/image.png")