"""Confusion matrix generation."""
import numpy as np
from sklearn.metrics import confusion_matrix

def generate_confusion_matrix(predictions: list[str], ground_truth: list[str]) -> np.ndarray:
    labels = sorted(set(predictions) | set(ground_truth))
    return confusion_matrix(ground_truth, predictions, labels=labels)