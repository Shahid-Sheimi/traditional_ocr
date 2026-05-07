"""Type definitions."""
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class OCRResult:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]

@dataclass
class ClassificationResult:
    label: str
    confidence: float
    metadata: dict