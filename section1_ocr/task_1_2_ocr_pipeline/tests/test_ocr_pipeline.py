"""
Unit tests for OCR pipeline (ocr_pipeline.py)

Tests cover:
- Clean image: Basic OCR on preprocessed image
- Skewed image: OCR with deskewing pre-applied  
- Low-contrast image: OCR with contrast enhancement
- Image with page metadata: Ensure metadata is filtered out

Note: These tests require the Doctr OCR engine to be installed.
Run with: pytest section1_ocr/task_1_2_ocr_pipeline/tests/test_ocr_pipeline.py
"""

import cv2
import numpy as np
import tempfile
import os
import pytest
from pathlib import Path


def create_test_image(text_lines=None, width=400, height=200, skew_angle=0):
    """
    Create a synthetic test image with text-like content.
    
    Args:
        text_lines: List of (text, y_position) tuples
        width: Image width
        height: Image height
        skew_angle: Rotation angle in degrees (simulates skew)
        
    Returns:
        Tuple of (image_array, temp_file_path)
    """
    # Create white image
    img = np.ones((height, width), dtype=np.uint8) * 255
    
    # Default text lines if none provided
    if text_lines is None:
        text_lines = [
            ("This is a test document.", 40),
            ("It contains multiple sentences for OCR testing.", 70),
            (("We use it to verify that the pipeline works correctly."), 100),
            ("The quick brown fox jumps over the lazy dog.", 130),
        ]
    
    # Draw text
    for text, y_pos in text_lines:
        cv2.putText(
            img, text, (20, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2,
            cv2.LINE_AA
        )
    
    # Apply skew if requested
    if skew_angle != 0:
        center = (width // 2, height // 2)
        M = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
        img = cv2.warpAffine(img, M, (width, height), 
                            borderMode=cv2.BORDER_REPLICATE)
    
    # Save to temp file
    fd, path = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    cv2.imwrite(path, img)
    
    return img, path


def create_image_with_metadata(width=400, height=250):
    """
    Create test image with metadata at the top (title/date).
    
    The OCR should filter out the title and date lines.
    """
    img = np.ones((height, width), dtype=np.uint8) * 255
    
    # Metadata at top (should be filtered)
    # Use "Title:" prefix to match metadata detection pattern
    cv2.putText(img, "Title: My Document", (50, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(img, "Date: 05/12/2026", (50, 55),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    
    # Actual content (should be extracted)
    cv2.putText(img, "This is the first sentence of the document.", 
               (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    cv2.putText(img, "Here is another sentence for testing purposes.",
               (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    cv2.putText(img, "The third sentence completes our test set.",
               (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    
    fd, path = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    cv2.imwrite(path, img)
    
    return img, path


def create_low_contrast_image(width=400, height=200):
    """
    Create a low-contrast test image.
    """
    # Create with gray background instead of white
    img = np.ones((height, width), dtype=np.uint8) * 200
    
    # Dark gray text instead of black (low contrast)
    cv2.putText(img, "Low contrast test document.", (20, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, 100, 2)
    cv2.putText(img, "Sentence number two is here.", (20, 90),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, 100, 2)
    cv2.putText(img, "This has lower contrast between text and background.",
               (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 100, 2)
    cv2.putText(img, "Testing OCR robustness.", (20, 150),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, 100, 2)
    
    fd, path = tempfile.mkstemp(suffix='.png')
    os.close(fd)
    cv2.imwrite(path, img)
    
    return img, path


@pytest.mark.doctr
def test_clean_image():
    """
    Test OCR pipeline on clean, well-formatted image.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_test_image()
    
    try:
        # Run OCR pipeline (skip preprocessing since image is already clean)
        result = process_image(
            temp_path,
            use_preprocessing=False,
            remove_metadata=False,
            cleanup=True
        )
        
        # Basic assertions
        assert isinstance(result, dict)
        assert 'raw_text' in result
        assert 'sentences' in result
        assert 'low_confidence_regions' in result
        assert isinstance(result['raw_text'], str)
        assert isinstance(result['sentences'], list)
        assert isinstance(result['low_confidence_regions'], list)
        
        # Should have extracted some text
        assert len(result['raw_text']) > 0
        
        # Should have at least 2 sentences
        assert len(result['sentences']) >= 2
        
        # All sentences should be strings
        for sent in result['sentences']:
            assert isinstance(sent, str)
            assert len(sent) > 0
        
        # Raw text should contain key words from test image
        raw_lower = result['raw_text'].lower()
        assert any(word in raw_lower for word in ['test', 'document', 'sentence'])
        
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_skewed_image():
    """
    Test OCR pipeline on skewed image (preprocessing should deskew).
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_test_image(skew_angle=15)
    
    try:
        # Run with preprocessing enabled (should deskew)
        result = process_image(
            temp_path,
            use_preprocessing=True,
            remove_metadata=False,
            cleanup=True
        )
        
        assert isinstance(result, dict)
        assert len(result['raw_text']) > 0
        assert len(result['sentences']) >= 2
        
        # Should still extract meaningful text despite skew
        raw_lower = result['raw_text'].lower()
        assert any(word in raw_lower for word in ['test', 'document', 'sentence'])
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_low_contrast_image():
    """
    Test OCR pipeline on low-contrast image.
    Preprocessing should enhance contrast.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_low_contrast_image()
    
    try:
        result = process_image(
            temp_path,
            use_preprocessing=True,
            remove_metadata=False,
            cleanup=True
        )
        
        assert isinstance(result, dict)
        assert 'raw_text' in result
        assert 'sentences' in result
        
        # Should still extract some text
        assert len(result['raw_text']) > 0
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_metadata_filtering():
    """
    Test that metadata (title, date at top of page) is excluded from sentences.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_image_with_metadata()
    
    try:
        # Run with metadata removal enabled
        result = process_image(
            temp_path,
            use_preprocessing=False,
            remove_metadata=True,
            cleanup=True
        )
        
        assert isinstance(result, dict)
        assert isinstance(result['sentences'], list)
        
        # Metadata should NOT appear in sentences
        sentence_text = ' '.join(result['sentences']).lower()
        
        # Check that metadata indicators are not in sentences
        metadata_indicators = [
            'title:',   # our title line starts with "Title:"
            'date:'     # date line starts with "Date:"
        ]
        for indicator in metadata_indicators:
            assert indicator not in sentence_text, \
                f"Metadata '{indicator}' should not be in sentences"
        
        # But the actual content sentences SHOULD be present
        # (at least some of them)
        content_words = ['first sentence', 'another sentence', 'third sentence']
        found_content = any(word in sentence_text for word in content_words)
        assert found_content, \
            "At least some content sentences should be extracted"
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_metadata_not_filtered_when_disabled():
    """
    Test that metadata IS included when remove_metadata is False.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_image_with_metadata()
    
    try:
        # Run with metadata removal disabled
        result = process_image(
            temp_path,
            use_preprocessing=False,
            remove_metadata=False,
            cleanup=True
        )
        
        sentence_text = ' '.join(result['sentences']).lower()
        
        # Metadata should appear in sentences
        assert 'title' in sentence_text.lower() or \
               'date' in sentence_text.lower(), \
            "Metadata should be in sentences when remove_metadata=False"
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_low_confidence_flagging():
    """
    Test that low_confidence_regions is a list of dicts with proper keys.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_test_image()
    
    try:
        result = process_image(
            temp_path,
            use_preprocessing=False,
            remove_metadata=False,
            cleanup=True
        )
        
        low_conf = result['low_confidence_regions']
        
        assert isinstance(low_conf, list)
        
        # Each entry should be a dict with expected keys
        for region in low_conf:
            assert isinstance(region, dict)
            assert 'text' in region
            assert 'confidence' in region
            assert 'geometry' in region
            assert isinstance(region['text'], str)
            assert isinstance(region['confidence'], (int, float))
            assert isinstance(region['geometry'], dict)
        
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@pytest.mark.doctr
def test_temp_file_cleanup():
    """
    Test that temporary files are cleaned up when cleanup=True.
    """
    from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image
    
    _, temp_path = create_test_image()
    
    result = process_image(
        temp_path,
        use_preprocessing=True,
        cleanup=True
    )
    
    # Temp file should be cleaned up
    assert result['temp_file'] is None
    
    os.unlink(temp_path)