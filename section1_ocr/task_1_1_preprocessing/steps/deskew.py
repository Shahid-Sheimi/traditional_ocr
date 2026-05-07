"""Deskewing step using minAreaRect."""
import cv2
import numpy as np


def compute_skew_angle(image: np.ndarray) -> float:
    coords = np.column_stack(np.where(image > 0))

    if len(coords) < 50:
        return 0.0

    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = 90 + angle

    return -angle


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Correct skew using minAreaRect.
    Helps handwriting by aligning text horizontally, reducing OCR errors on slanted characters.
    """
    angle = compute_skew_angle(image)

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )