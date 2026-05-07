#!/usr/bin/env python3
"""
Master orchestrator for handwritten OCR pipeline.

Runs:
- Section 1: Handwritten OCR extraction
- Section 2: Local sentence classification
- Section 4: Source-Fidelity metrics
"""

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def classify_sentence(sentence: str) -> str:
    """
    Simple local handwritten-note classifier.
    """

    s = sentence.lower()

  

    if re.search(r"\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}", s):
        return "date_note"

    return "general_note"


def run_section1():
    """
    Section 1: OCR extraction from handwritten notes.
    """

    print("\n=== Section 1: Handwritten OCR Extraction ===\n")

    image_path = PROJECT_ROOT / "teseracttest.png"

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return None

    try:
        from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image

        result = process_image(str(image_path))

        extracted_text = result.get("text", "")
        extracted_sentences = result.get("sentences", [])
        low_confidence = result.get("low_confidence", [])

        print("========== EXTRACTED TEXT ==========\n")
        print(extracted_text)

        print("\n========== EXTRACTED SENTENCES ==========\n")

        for idx, sentence in enumerate(extracted_sentences, start=1):
            print(f"{idx}. {sentence}")

        print("\n========== OCR STATS ==========\n")
        print(f"Total sentences       : {len(extracted_sentences)}")
        print(f"Low confidence regions: {len(low_confidence)}")

        return extracted_sentences

    except Exception as e:
        import traceback

        print(f"Section 1 failed: {e}")
        traceback.print_exc()

        return None


def run_section2(sentences):
    """
    Section 2: Local handwritten-note classification.
    """

    print("\n=== Section 2: Local Classification ===\n")

    if not sentences:
        print("No OCR sentences found.")
        return

    print("========== CLASSIFICATION RESULTS ==========\n")

    for idx, sentence in enumerate(sentences, start=1):

        category = classify_sentence(sentence)

        print(f"{idx}. Sentence : {sentence}")
        print(f"   Category : {category}")
        print("-" * 60)


def run_section4():
    """
    Section 4: Source Fidelity metrics.
    """

    print("\n=== Section 4: Source Fidelity Metrics ===\n")

    try:
        from section4.source_fidelity import sfs, cer

        examples = [
            ("I gots to go", "I got to go"),
            ("The quick brown fox", "The quick brown fx"),
            ("colour", "color"),
        ]

        for gt, pred in examples:

            print(f"Ground Truth : {gt}")
            print(f"Prediction   : {pred}")
            print(f"CER          : {cer(gt, pred):.4f}")
            print(f"SFS          : {sfs(gt, pred):.4f}")

            print("-" * 50)

    except Exception as e:
        import traceback

        print(f"Section 4 failed: {e}")
        traceback.print_exc()


def main():

    parser = argparse.ArgumentParser(
        description="Handwritten OCR Processing Pipeline"
    )

    parser.add_argument(
        "--section1",
        action="store_true",
        help="Run OCR only",
    )

    parser.add_argument(
        "--section2",
        action="store_true",
        help="Run local classification only",
    )

    parser.add_argument(
        "--section4",
        action="store_true",
        help="Run source-fidelity metrics only",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all sections",
    )

    args = parser.parse_args()

    # Default
    if not any([
        args.section1,
        args.section2,
        args.section4,
        args.all,
    ]):
        args.all = True

    try:

        extracted_sentences = None

        # OCR
        if args.all or args.section1:
            extracted_sentences = run_section1()

        # Local classification
        if args.all or args.section2:

            if extracted_sentences is None:
                extracted_sentences = run_section1()

            run_section2(extracted_sentences)

        # Metrics
        if args.all or args.section4:
            run_section4()

    except KeyboardInterrupt:
        sys.exit(1)

    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()