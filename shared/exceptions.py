"""Custom exceptions."""

class OCRPipelineError(Exception):
    pass

class ClassificationError(Exception):
    pass

class LowConfidenceError(Exception):
    pass