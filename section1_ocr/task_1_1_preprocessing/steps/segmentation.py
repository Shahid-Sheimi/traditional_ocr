"""Segmentation step using morphological operations."""
import cv2
import numpy as np

def remove_noise(image: np.ndarray) -> np.ndarray:
    """
    Morphological opening to remove small noise particles.
    Helps handwriting by eliminating isolated pixels while maintaining character shape.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

def segment(image: np.ndarray) -> list[np.ndarray]:
    """Segment image into text lines/components."""
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for cnt in sorted(contours, key=lambda c: cv2.boundingRect(c)[1]):  # Sort by y position
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 5:  # Filter out tiny noise
            segments.append(image[y:y+h, x:x+w])
    return segments