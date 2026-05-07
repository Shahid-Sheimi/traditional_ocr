#!/usr/bin/env python3
"""Diagnostic: reproduce the Doctr error in isolation."""
import sys
import tempfile
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

def main():
    # Find an existing test image
    test_image = PROJECT_ROOT / "section1_ocr" / "task_1_1_preprocessing" / "tests" / "test_clean.png"
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        # Create one
        import cv2
        import numpy as np
        img = np.ones((100, 300), dtype=np.uint8) * 255
        cv2.putText(img, 'Test text.', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        test_image = PROJECT_ROOT / "tmp_test.png"
        cv2.imwrite(str(test_image), img)

    print(f"Using image: {test_image}")

    # Step 1: Preprocess
    from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image
    processed = preprocess_image(str(test_image))
    print(f"Preprocessed: shape={processed.shape}, dtype={processed.dtype}")

    # Step 2: Save to temp
    import cv2
    temp_fd, temp_path = tempfile.mkstemp(suffix='.png')
    os.close(temp_fd)
    success = cv2.imwrite(temp_path, processed)
    print(f"cv2.imwrite success={success}, file exists={os.path.exists(temp_path)}, size={os.path.getsize(temp_path) if os.path.exists(temp_path) else 'N/A'}")

    # Step 3: Load with Doctr
    try:
        from doctr.io import DocumentFile
        print(f"DocumentFile type: {type(DocumentFile)}")
        print(f"Calling DocumentFile.from_images('{temp_path}')...")
        doc = DocumentFile.from_images(temp_path)
        print(f"doc type: {type(doc)}, len={len(doc)}")
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

if __name__ == "__main__":
    main()