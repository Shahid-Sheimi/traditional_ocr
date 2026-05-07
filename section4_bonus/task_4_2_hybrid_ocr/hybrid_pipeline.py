"""Hybrid OCR pipeline with multiple engines and fallback."""
from section1_ocr.task_1_2_ocr_pipeline.engines.tesseract_engine import TesseractEngine
from section1_ocr.task_1_2_ocr_pipeline.engines.paddle_engine import PaddleEngine
from fallback_llm import llm_fallback
from confidence_router import route_by_confidence
from merge_strategy import merge_results

class HybridOCRPipeline:
    def __init__(self):
        self.engines = [TesseractEngine(), PaddleEngine()]

    def process(self, image) -> str:
        results = [e.extract(image) for e in self.engines]
        return route_by_confidence(results, image)