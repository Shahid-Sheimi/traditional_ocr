"""SFS (Semantic Fidelity Score) metric."""
from difflib import SequenceMatcher

def sfs_score(pred: str, gt: str) -> float:
    return SequenceMatcher(None, pred.lower(), gt.lower()).ratio()

def batch_sfs(predictions: list[str], ground_truth: list[str]) -> float:
    scores = [sfs_score(p, g) for p, g in zip(predictions, ground_truth)]
    return sum(scores) / len(scores) if scores else 0.0