"""Batch processing utility."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from .classifier import classify

def process_batch(texts: list[str], max_workers: int = 4) -> list[dict]:
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(classify, t): t for t in texts}
        for future in as_completed(futures):
            results.append(future.result())
    return results