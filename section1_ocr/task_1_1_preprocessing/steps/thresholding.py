"""Thresholding step using adaptive Gaussian."""
import cv2
import numpy as np

def threshold(image: np.ndarray) -> np.ndarray:
    """
    Adaptive Gaussian thresholding.
    Helps handwriting by adapting to varying illumination across the page.
    """
    return cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, blockSize=15, C=10
    )