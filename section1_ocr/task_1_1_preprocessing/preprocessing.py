import cv2
import numpy as np
from .steps.deskew import deskew
from .steps.contrast import enhance_contrast
from .steps.denoise import remove_noise
from .steps.thresholding import threshold


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk and apply preprocessing steps
    to maximise OCR accuracy on handwritten text.
    Returns a cleaned grayscale numpy array (uint8).
    
    Preprocessing steps applied:
    1. Deskewing: Corrects rotation/skew using minAreaRect.
    2. Contrast Enhancement (CLAHE): Improves faint ink visibility.
    3. Noise Removal (Median Filtering): Reduces sensor noise and paper texture.
    
    Note: Binarization and morphological closing are intentionally omitted
    for handwriting to preserve stroke topology and avoid character fusion.
    """
    # Load image in grayscale
    if not cv2.haveImageReader(image_path):
        raise FileNotFoundError(f"Could not load image at {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not load image at {image_path}")
    
    # Apply preprocessing steps
    image = deskew(image)
    image = enhance_contrast(image)
    image = remove_noise(image)

    # For handwritten text, keep grayscale - no binarization or morphological operations
    # image = threshold(image)

    # Morphological closing removed for handwritten text to preserve letter shapes
    # kernel = np.ones((2, 2), np.uint8)
    # image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    
    return image