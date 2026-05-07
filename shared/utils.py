"""Utility functions."""
from typing import Any

def chunk_list(lst: list[Any], size: int) -> list[list[Any]]:
    return [lst[i:i + size] for i in range(0, len(lst), size)]

def safe_divide(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0