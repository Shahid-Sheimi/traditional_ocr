"""Sentence-level F1 score with token-overlap matching.

For each ground-truth sentence, we check if there exists a predicted sentence
with token overlap >= 50%. This defines a match. Then compute:
- Precision = (# matches) / (# predicted sentences)
- Recall = (# matches) / (# ground-truth sentences)
- F1 = harmonic mean
"""
from typing import List, Set
import re


def _tokenise(text: str) -> List[str]:
    """Simple whitespace tokenisation."""
    return [t for t in re.split(r'\s+', text.strip()) if t]


def _overlap_fraction(tokens_a: List[str], tokens_b: List[str]) -> float:
    """Jaccard-style overlap: |A ∩ B| / min(|A|, |B|) to be conservative."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    return intersection / min(len(set_a), len(set_b))


def sentence_f1(pred: str, gt: str, threshold: float = 0.5) -> float:
    """
    Compute sentence-level F1 between predicted and ground-truth texts.
    
    Args:
        pred: Predicted full text (may contain multiple sentences)
        gt: Ground-truth full text
        threshold: Minimum token-overlap fraction to count as a match (default 0.5)
    
    Returns:
        F1 score in [0, 1]
    """
    # Split on sentence terminators (., !, ?) while keeping tokens
    # Use a simple split; more sophisticated splitting could use the pipeline's segmenter
    pred_sents = [s.strip() for s in re.split(r'[.!?]+', pred) if s.strip()]
    gt_sents = [s.strip() for s in re.split(r'[.!?]+', gt) if s.strip()]
    
    if not gt_sents:
        return 0.0 if pred_sents else 1.0
    
    matched_gt = set()
    matched_pred = set()
    
    # Greedy matching: for each GT sentence, find best-matching predicted sentence
    for i, gt_sent in enumerate(gt_sents):
        gt_tokens = _tokenise(gt_sent)
        best_j = None
        best_overlap = 0.0
        for j, pred_sent in enumerate(pred_sents):
            if j in matched_pred:
                continue
            pred_tokens = _tokenise(pred_sent)
            overlap = _overlap_fraction(gt_tokens, pred_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_j = j
        
        if best_overlap >= threshold and best_j is not None:
            matched_gt.add(i)
            matched_pred.add(best_j)
    
    recall = len(matched_gt) / len(gt_sents) if gt_sents else 0.0
    precision = len(matched_pred) / len(pred_sents) if pred_sents else 0.0
    
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)