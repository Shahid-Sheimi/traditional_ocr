"""Noise removal step using median filtering."""
import cv2
import numpy as np

def remove_noise(image: np.ndarray) -> np.ndarray:
    """Median filtering for salt-and-pepper noise.
    Helps handwriting by removing speckles that could be mistaken for ink marks.
    """
    return cv2.medianBlur(image, 3)