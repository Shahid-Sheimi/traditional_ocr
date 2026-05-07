#!/usr/bin/env python3
"""Quick sanity check that the preprocessing -> OCR pipeline logic is sound."""

import sys
import tempfile
import os
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

def test_preprocessing_output():
    """Verify preprocess_image returns a numpy array."""
    from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image
    import cv2
    import numpy as np

    # Create synthetic test image
    img = np.ones((100, 200), dtype=np.uint8) * 255
    cv2.putText(img, 'Test', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    cv2.imwrite(tmp.name, img)
    tmp.close()

    try:
        processed = preprocess_image(tmp.name)
        assert isinstance(processed, np.ndarray), "preprocess_image must return numpy array"
        assert processed.dtype == np.uint8, "must be uint8"
        print(f"✓ Preprocessing works: shape={processed.shape}, dtype={processed.dtype}")
    finally:
        os.unlink(tmp.name)


def test_doctr_engine_interface():
    """Verify the doctr engine's extract_text_and_sentences can be called."""
    from section1_ocr.task_1_2_ocr_pipeline.engines.doctr_engine import extract_text_and_sentences
    import cv2
    import numpy as np

    # Create synthetic test image with readable text
    img = np.ones((100, 400), dtype=np.uint8) * 255
    cv2.putText(img, 'Hello world test.', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.putText(img, 'Second sentence.', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    tmp = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    cv2.imwrite(tmp.name, img)
    tmp.close()

    try:
        # This will only work if doctr is installed
        try:
            text, sentences, low_conf = extract_text_and_sentences(tmp.name)
            print(f"✓ Doctr extraction succeeded")
            print(f"  Text: {text[:80]}")
            print(f"  Sentences: {len(sentences)}")
            print(f"  Low-conf: {len(low_conf)}")
        except ImportError as e:
            print(f"⊗ Doctr not installed: {e}")
    finally:
        os.unlink(tmp.name)


def test_evaluation_metrics():
    """Verify evaluation code runs."""
    try:
        from section1_ocr.task_1_3_evaluation.eval import evaluate_sample
        result = evaluate_sample("hello world", "hello world")
        assert result['cer'] == 0.0
        assert result['wer'] == 0.0
        assert result['sentence_f1'] == 1.0
        print(f"✓ Evaluation metrics work: CER={result['cer']}, WER={result['wer']}, F1={result['sentence_f1']:.2f}")
    except Exception as e:
        print(f"⊗ Evaluation failed: {e}")


def test_sfs_metric():
    """Verify SFS metric."""
    try:
        from section4.source_fidelity import sfs, cer
        gt = "I gots to go"
        pred_norm = "I got to go"
        pred_typo = "I goys to go"
        print(f"✓ SFS metric available")
        print(f"  GT: '{gt}'")
        print(f"  Normalised: '{pred_norm}' → CER={cer(gt, pred_norm):.3f}, SFS={sfs(gt, pred_norm):.3f}")
        print(f"  Typo:       '{pred_typo}' → CER={cer(gt, pred_typo):.3f}, SFS={sfs(gt, pred_typo):.3f}")
    except ImportError as e:
        print(f"⊗ SFS dependencies missing: {e}")


if __name__ == "__main__":
    print("=== Section 1 Preprocessing ===")
    test_preprocessing_output()
    print()
    print("=== Section 1 OCR Engine ===")
    test_doctr_engine_interface()
    print()
    print("=== Section 1 Evaluation ===")
    test_evaluation_metrics()
    print()
    print("=== Section 4 SFS Metric ===")
    test_sfs_metric()
