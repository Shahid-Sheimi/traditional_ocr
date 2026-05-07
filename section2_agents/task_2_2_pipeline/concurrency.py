"""Thread-safe execution utilities."""
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Any

_lock = threading.Lock()

def thread_safe_execute(func: Callable, *args, **kwargs) -> Any:
    with _lock:
        return func(*args, **kwargs)

def run_concurrent(funcs: list[Callable], *args, max_workers: int = 4) -> list[Any]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(lambda f: f(*args), funcs))