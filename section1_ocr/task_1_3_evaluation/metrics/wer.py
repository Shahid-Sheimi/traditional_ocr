"""Word Error Rate."""
from Levenshtein import distance as lev_distance
from shared.utils import chunk_list

def wer(pred: str, gt: str) -> float:
    pred_words = pred.split()
    gt_words = gt.split()
    if not gt_words:
        return 0.0
    return lev_distance(pred_words, gt_words) / len(gt_words)