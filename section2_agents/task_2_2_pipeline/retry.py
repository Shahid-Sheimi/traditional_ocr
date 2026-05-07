"""Retry logic with exponential backoff."""
import time
import random
from typing import Callable, Any
from functools import wraps

def with_retry(func: Callable, *args, max_retries: int = 3, base_delay: float = 1.0) -> Any:
    for attempt in range(max_retries):
        try:
            return func(*args)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt) + random.random()
            time.sleep(delay)
    return func(*args)