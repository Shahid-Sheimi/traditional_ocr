"""Composite score from multiple metrics."""

def composite_score(pred: str, gt: str, weights: dict = None) -> float:
    from .cer import cer
    from .wer import wer
    from .sentence_f1 import sentence_f1
    weights = weights or {"cer": 0.3, "wer": 0.4, "f1": 0.3}
    return weights["cer"] * (1 - cer(pred, gt)) + weights["wer"] * (1 - wer(pred, gt)) + weights["f1"] * sentence_f1(pred, gt)