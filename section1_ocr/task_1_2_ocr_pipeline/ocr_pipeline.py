"""
OCR Pipeline - Text Extraction & Sentence Segmentation (Task 1.2)

Integrates:
- Task 1.1 preprocessing (deskew, CLAHE, median denoise) applied automatically
- Doctr OCR engine (db_resnet50 + PARSeq) for text extraction
- Rule-based sentence segmentation (no LLM)
- Page metadata filtering (title, date, page numbers)
- Low-confidence region flagging
"""

from typing import Dict, Any

from section1_ocr.task_1_2_ocr_pipeline.engines.doctr_engine import extract_text_and_sentences


def ocr_pipeline(
    image_path: str,
    confidence_threshold: float = 0.5,
    remove_metadata: bool = True
) -> Dict[str, Any]:
    """
    Run the full OCR pipeline.

    Args:
        image_path: Path to input image file
        confidence_threshold: Words with confidence below this are flagged (default 0.5)
        remove_metadata: If True, filter out title/date/page-number lines (default True)

    Returns:
        Dict with keys:
            raw_text: str
            sentences: List[str]
            low_confidence_regions: List[dict]
            num_sentences: int
            num_low_confidence: int
    """
    raw_text, sentences, low_confidence_regions = extract_text_and_sentences(
        image_path,
        confidence_threshold=confidence_threshold,
        remove_metadata=remove_metadata
    )

    return {
        'raw_text': raw_text,
        'sentences': sentences,
        'low_confidence_regions': low_confidence_regions,
        'num_sentences': len(sentences),
        'num_low_confidence': len(low_confidence_regions),
    }


def process_image(
    image_path: str,
    confidence_threshold: float = 0.5,
    use_preprocessing: bool = True,
    remove_metadata: bool = True,
    cleanup: bool = True
) -> Dict[str, Any]:
    """
    Convenience wrapper compatible with existing tests and scripts.

    Parameters `use_preprocessing` and `cleanup` are accepted for
    backward compatibility but have no effect: preprocessing is always
    applied inside the OCR engine and no temporary files remain on disk.
    """
    result = ocr_pipeline(
        image_path,
        confidence_threshold=confidence_threshold,
        remove_metadata=remove_metadata
    )
    result['temp_file'] = None
    return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Usage: python ocr_pipeline.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = process_image(image_path)

        image_dir = Path(image_path).parent
        md_file = image_dir / "ocr_output.md"
        with open(md_file, 'w') as f:
            f.write("# OCR Pipeline Results\n\n")
            f.write(f"Sentences extracted: {result['num_sentences']}\n")
            f.write(f"Low-confidence regions: {result['num_low_confidence']}\n\n")
            f.write("## Sentences\n")
            for i, sent in enumerate(result['sentences'], 1):
                f.write(f"{i}. {sent}\n")
            if result['low_confidence_regions']:
                f.write("\n## Low Confidence Regions\n")
                for region in result['low_confidence_regions'][:10]:
                    f.write(f"  '{region['text']}' (conf: {region['confidence']:.2f})\n")
                if len(result['low_confidence_regions']) > 10:
                    f.write(f"  ... and {len(result['low_confidence_regions'])-10} more\n")
            f.write(f"\n## Full Text ({len(result['raw_text'])} chars)\n")
            f.write(result['raw_text'])

        print(f"Results written to {md_file}")

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)