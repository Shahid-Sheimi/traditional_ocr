"""
Source-Fidelity Score (SFS) Metric

Measures the proportion of characters preserved verbatim from source to transcription,
with special handling for non-standard forms that are prone to silent normalisation.
"""

from typing import List, Tuple
import numpy as np

try:
    import Levenshtein
except ImportError:
    raise ImportError("Install python-Levenshtein: pip install python-Levenshtein")


# Custom substitution cost matrix
# Map certain non-standard tokens to standard forms with increased penalty
NON_STANDARD_MAP = {
    # Dialectal / colloquial
    'gots': 'got',
    'wanna': 'want to',
    'finna': 'fixing to',
    'yall': 'you all',
    'aint': "isn't",
    'gonna': 'going to',
    'lemme': 'let me',
    'kinda': 'kind of',
    'sorta': 'sort of',
    'shoulda': 'should have',
    'coulda': 'could have',
    'woulda': 'would have',
    'wassup': 'what is up',
    'yo': 'hello',
    # Common OCR-induced normalisations that might actually be intentional
    'colour': 'color',    # British -> American
    'centre': 'center',
    'theatre': 'theater',
}


def _token_align(ground_truth: str, predicted: str) -> List[Tuple[str, str, str]]:
    """
    Align ground truth and predicted strings at word level with edit script.
    Returns list of (operation, gt_token, pred_token).
    Operations: 'match', 'sub', 'ins', 'del'
    """
    import Levenshtein  # python-Levenshtein
    gt_tokens = list(ground_truth)
    pred_tokens = list(predicted)
    
    # Character-level alignment via Levenshtein
    ops = Levenshtein.opcodes(ground_truth, predicted)
    
    aligned = []
    for op, i1, i2, j1, j2 in ops:
        if op == 'equal':
            aligned.append(('match', ground_truth[i1:i2], predicted[j1:j2]))
        elif op == 'replace':
            aligned.append(('sub', ground_truth[i1:i2], predicted[j1:j2]))
        elif op == 'insert':
            aligned.append(('ins', '', predicted[j1:j2]))
        elif op == 'delete':
            aligned.append(('del', ground_truth[i1:i2], ''))
    return aligned


def sfs(ground_truth: str, predicted: str) -> float:
    """
    Compute Source-Fidelity Score between 0 and 1.
    
    Higher score means predicted text preserves original text verbatim.
    Penalises substitutions that normalise non-standard forms.
    
    Parameters
    ----------
    ground_truth : str
        Original transcription (may contain non-standard forms)
    predicted : str
        OCR/LLM output
    
    Returns
    -------
    float
        Fidelity score in [0, 1]. 1 = perfect preservation.
    """
    aligned = _token_align(ground_truth, predicted)
    
    total_cost = 0
    normalisation_penalty = 2  # extra cost for normalising non-standard forms
    
    for op, gt, pred in aligned:
        length = max(len(gt), len(pred)) or 1  # avoid divide-by-zero
        
        if op == 'match':
            cost = 0
        elif op == 'sub':
            # Check if this is a non-standard -> standard substitution
            gt_lower = gt.lower()
            pred_lower = pred.lower()
            
            # If gt is a known non-standard word and pred is its standard form
            if gt_lower in NON_STANDARD_MAP and NON_STANDARD_MAP[gt_lower] == pred_lower:
                cost = normalisation_penalty * length
            # Or if it's the reverse (standard -> non-standard)
            elif pred_lower in NON_STANDARD_MAP and NON_STANDARD_MAP[pred_lower] == gt_lower:
                cost = normalisation_penalty * length
            else:
                cost = length  # base cost
        elif op == 'ins':
            cost = len(pred)  # inserted characters
        elif op == 'del':
            cost = len(gt)   # deleted characters
        
        total_cost += cost
    
    # Normalised adjusted cost
    max_possible = max(len(ground_truth), len(predicted)) or 1
    adjusted_cer = total_cost / max_possible
    return max(0.0, 1.0 - adjusted_cer)


def cer(ground_truth: str, predicted: str) -> float:
    """Standard Character Error Rate (Levenshtein distance / length)."""
    import Levenshtein
    dist = Levenshtein.distance(ground_truth, predicted)
    max_len = max(len(ground_truth), len(predicted)) or 1
    return dist / max_len


# Worked examples for documentation

if __name__ == "__main__":
    # Example 1: Normalisation vs random error
    gt1 = "I gots to go"
    pred1_wrong_norm = "I got to go"   # normalized non-standard
    pred1_random = "I goys to go"      # random typo
    
    print("=== Example 1: Non-standard normalisation ===")
    print(f"GT:     '{gt1}'")
    print(f"Pred1 (normalised): '{pred1_wrong_norm}'")
    print(f"Pred2 (random typo): '{pred1_random}'")
    print(f"CER Pred1: {cer(gt1, pred1_wrong_norm):.3f}")
    print(f"CER Pred2: {cer(gt1, pred1_random):.3f}")
    print(f"SFS Pred1: {sfs(gt1, pred1_wrong_norm):.3f}  ← lower due to intentional normalisation")
    print(f"SFS Pred2: {sfs(gt1, pred1_random):.3f}  ← higher despite random error?")
    
    # Pred2 might actually have higher SFS if 'goys' is seen as random and counted as many errors
    # But let's see
    
    # Example 2: Truly identical
    gt2 = "The quick brown fox"
    pred2_perfect = "The quick brown fox"
    pred2_typo = "The quick brown fx"
    
    print("\n=== Example 2: Simple typo ===")
    print(f"GT:     '{gt2}'")
    print(f"Pred perfect: '{pred2_perfect}'")
    print(f"Pred typo:    '{pred2_typo}'")
    print(f"CER pred perfect: {cer(gt2, pred2_perfect):.3f}")
    print(f"CER pred typo:    {cer(gt2, pred2_typo):.3f}")
    print(f"SFS perfect: {sfs(gt2, pred2_perfect):.3f}")
    print(f"SFS typo:    {sfs(gt2, pred2_typo):.3f}")
    
    # Edge case demonstration
    print("\n=== Edge case: GT itself has OCR error ===")
    gt3 = "Tne quick brown fox"  # typo in gold (was meant to be 'The')
    pred3 = "The quick brown fox"
    print(f"GT (with error): '{gt3}'")
    print(f"Pred (clean):    '{pred3}'")
    print(f"SFS: {sfs(gt3, pred3):.3f}")
    print("SFS here is misleading: pred is actually 'more correct' than gold, "
          "but SFS counts it as error because we assume gold is source truth.")