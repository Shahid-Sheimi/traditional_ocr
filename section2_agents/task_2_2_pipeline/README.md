# Task 2.2 Pipeline

## Usage

```python
from task_2_2_pipeline.classifier import classify, classify_batch

# Single classification
result = classify("Your text here")

# Batch classification
results = classify_batch(["text1", "text2", "text3"])
```

## Architecture

- `classifier.py`: Main orchestrator
- `agents/`: Individual agent implementations
- `batch_processor.py`: Parallel processing
- `retry.py`: Exponential backoff handling