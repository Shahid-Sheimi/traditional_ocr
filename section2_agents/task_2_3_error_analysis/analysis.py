"""Error analysis module."""
from collections import Counter
from shared.exceptions import ClassificationError

def analyze_errors(predictions: list[dict], ground_truth: list[str]) -> dict:
    errors = []
    for pred, gt in zip(predictions, ground_truth):
        if pred.get("label") != gt:
            errors.append({"predicted": pred.get("label"), "actual": gt})
    return {"total_errors": len(errors), "error_types": Counter(e["predicted"] for e in errors)}