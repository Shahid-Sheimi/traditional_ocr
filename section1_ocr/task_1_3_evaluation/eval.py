"""Evaluation script for Section 1.3.

Accepts a JSON file of objects: { "sample_id": str, "ground_truth": str, "predicted": str }
Prints per-sample metrics and aggregate averages.
"""
import json
import sys
from pathlib import Path
from typing import List, Dict
from .metrics.cer import cer
from .metrics.wer import wer
from .metrics.sentence_f1 import sentence_f1
from .metrics.composite import composite_score


def evaluate_sample(pred: str, gt: str) -> dict:
    """Compute all metrics for a single sample."""
    return {
        "cer": cer(pred, gt),
        "wer": wer(pred, gt),
        "sentence_f1": sentence_f1(pred, gt),
        "composite": composite_score(pred, gt)
    }


def print_results_table(results: List[Dict], file=sys.stdout):
    """Print per-sample and aggregate results in a readable table."""
    if not results:
        print("No results to display.")
        return
    
    # Per-sample table
    header = f"{'ID':<20} {'CER':>8} {'WER':>8} {'Sent-F1':>9} {'Composite':>10}"
    separator = "-" * len(header)
    print("\n=== Per-Sample Results ===", file=file)
    print(header, file=file)
    print(separator, file=file)
    
    for r in results:
        print(
            f"{r['sample_id']:<20} "
            f"{r['cer']:>8.4f} "
            f"{r['wer']:>8.4f} "
            f"{r['sentence_f1']:>9.4f} "
            f"{r['composite']:>10.4f}",
            file=file
        )
    
    # Aggregate averages
    agg = {
        "cer_avg": sum(r['cer'] for r in results) / len(results),
        "wer_avg": sum(r['wer'] for r in results) / len(results),
        "sent_f1_avg": sum(r['sentence_f1'] for r in results) / len(results),
        "comp_avg": sum(r['composite'] for r in results) / len(results),
    }
    
    print("\n=== Aggregate Averages ===", file=file)
    print(f"{'CER mean:':<12} {agg['cer_avg']:>8.4f}", file=file)
    print(f"{'WER mean:':<12} {agg['wer_avg']:>8.4f}", file=file)
    print(f"{'Sent-F1:':<12} {agg['sent_f1_avg']:>8.4f}", file=file)
    print(f"{'Composite:':<12} {agg['comp_avg']:>8.4f}", file=file)


def main():
    if len(sys.argv) < 2:
        print("Usage: python eval.py <results_json>")
        print("  where <results_json> is a file containing:")
        print('  [{"sample_id": "...", "ground_truth": "...", "predicted": "..."}, ...]')
        sys.exit(1)
    
    json_path = Path(sys.argv[1])
    if not json_path.exists():
        print(f"Error: file not found: {json_path}")
        sys.exit(1)
    
    data = json.loads(json_path.read_text())
    if not isinstance(data, list):
        print("Error: JSON must be a list of objects.")
        sys.exit(1)
    
    results = []
    for item in data:
        sid = item.get('sample_id', 'unknown')
        gt = item.get('ground_truth', '')
        pred = item.get('predicted', '')
        metrics = evaluate_sample(pred, gt)
        metrics['sample_id'] = sid
        results.append(metrics)
    
    print_results_table(results)


if __name__ == "__main__":
    main()