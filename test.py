"""
Simple Doctr OCR test script.
Supports printed + handwritten text extraction.
"""

from doctr.io import DocumentFile
from doctr.models import ocr_predictor


def run_doctr_ocr(image_path: str):
    """
    Run OCR using Doctr.
    """

    # Load OCR model
    predictor = ocr_predictor(
        pretrained=True,
        det_arch="db_resnet50",
        reco_arch="crnn_vgg16_bn",
    )

    # Load image
    doc = DocumentFile.from_images(image_path)

    # Run OCR
    result = predictor(doc)

    # Export structured result
    output = result.export()

    print("\n========== OCR RESULT ==========\n")

    for page in output["pages"]:
        for block in page["blocks"]:
            for line in block["lines"]:

                line_text = " ".join(
                    [word["value"] for word in line["words"]]
                )

                print(line_text)


if __name__ == "__main__":

    image_path = "teseracttest.png"   # change image path here

    run_doctr_ocr(image_path)