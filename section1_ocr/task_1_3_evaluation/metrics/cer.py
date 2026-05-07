"""Character Error Rate."""
from Levenshtein import distance as lev_distance

def cer(pred: str, gt: str) -> float:
    if not gt:
        return 0.0
    return lev_distance(pred, gt) / len(gt)