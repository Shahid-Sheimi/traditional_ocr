# OCR and Agent Pipeline

A production-grade pipeline for handwritten and printed text OCR, sentence segmentation, and syntactic classification using a two-agent LLM architecture.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Section 1: OCR Preprocessing & Extraction](#section-1-ocr-preprocessing--extraction)
- [Section 2: Two-Agent Classification](#section-2-two-agent-classification)
- [Section 3: System Design & Model Lifecycle](#section-3-system-design--model-lifecycle)
- [Section 4: Bonus Tasks](#section-4-bonus-tasks)
- [API Keys](#api-keys)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

## Project Overview

This project implements a complete OCR pipeline for processing handwritten and printed documents, including:
- Image preprocessing (deskewing, contrast enhancement, noise removal)
- Multi-engine OCR support (Doctr, PaddleOCR, Azure Computer Vision)
- Rule-based sentence segmentation
- LLM-powered syntactic classification using a two-agent architecture
- Source-fidelity metrics for verbatim transcription quality

## Project Structure

```
├── run_all.py                                    # Master demo runner
├── requirements.txt                              # Python dependencies
├── .env.example                                  # Environment variables template
├── README.md                                     # This file
│
├── section1_ocr/                                 # Section 1: OCR Pipeline
│   ├── task_1_1_preprocessing/                   # Image preprocessing
│   │   ├── preprocessing.py                      # Main preprocessing orchestrator
│   │   └── steps/
│   │       ├── deskew.py                         # Deskew using minAreaRect
│   │       ├── contrast.py                       # CLAHE contrast enhancement
│   │       ├── denoise.py                        # Median filtering for noise removal
│   │       └── thresholding.py                   # (Currently commented out for handwriting)
│   │
│   └── task_1_2_ocr_pipeline/                    # OCR Engine Pipeline
│       ├── ocr_pipeline.py                       # Pipeline orchestrator
│       └── engines/
│           ├── doctr_engine.py                   # DB-ResNet + PARSeq model
│           ├── paddleocr.py                      # PaddleOCR wrapper
│           └── microsoftocr.py                   # Azure Computer Vision OCR
│
├── section2/                                     # Section 2: Classification
│   ├── classifier_agent/                         # Two-agent pipeline
│   │   └── classifier.py                         # Main classification logic
│   │
│   ├── classifier_agent_prompt.md                # Classifier Agent system prompt
│   ├── embedded_sentence_agent_prompt.md         # Embedded Agent prompt
│   ├── misclassification_examples.md             # 5 misclassification examples
│   ├── incomplete_examples.md                    # 2 incomplete examples
│   ├── error_analysis.md                         # Error analysis document
│   └── README.md                                 # Section 2 documentation
│
├── section3/                                     # Section 3: System Design
│   └── README.md                                 # Architecture, deprecation plan, fidelity essay
│
├── section4/                                     # Section 4: Bonus
│   ├── source_fidelity.py                        # SFS metric implementation
│   ├── hybrid_ocr_fallback.md                    # Hybrid OCR fallback proposal
│   └── README.md                                 # Section 4 documentation
│
└── shared/                                       # Shared utilities
    ├── config.py
    ├── exceptions.py
    ├── logger.py
    ├── types.py
    └── utils.py
```

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variables
cp .env.example .env
# Edit .env with your API keys
```

### System Dependencies

- **Tesseract OCR** (if using pytesseract): `sudo apt-get install tesseract-ocr` (Linux)
- **PaddleOCR binaries** are auto-downloaded on first run

### Python Dependencies

Key dependencies from `requirements.txt`:
- `opencv-python` - Image processing
- `python-doctr` - Doctr OCR library
- `paddlepaddle` / `paddleocr` - PaddleOCR
- `transformers` - HuggingFace transformers
- `torch` - PyTorch for deep learning models
- `numpy`, `scipy`, `scikit-image` - Scientific computing
- `openai` - OpenAI API client
- `tenacity` - Retry logic for rate limiting
- `Levenshtein` - Edit distance calculations

## Configuration

Create a `.env` file with the following variables:

```bash
# Required for Section 2 (Classification)
OPENAI_API_KEY=your_openai_api_key_here

# Optional OCR engines
AZURE_COMPUTER_VISION_ENDPOINT=https://your-region.api.cognitive.microsoft.com/
AZURE_COMPUTER_VISION_KEY=your_azure_key_here

# Optional for Section 1 demo
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

### Run All Sections

```bash
python run_all.py
```

### Run Specific Sections

```bash
python run_all.py --section1   # OCR only
python run_all.py --section2   # LLM classification (requires OPENAI_API_KEY)
python run_all.py --section4   # SFS metric demo
python run_all.py --all        # Run all sections
```

### Section 1: Direct OCR Usage

```python
from section1_ocr.task_1_2_ocr_pipeline.ocr_pipeline import process_image

result = process_image("path/to/image.png")
print(result["text"])         # Raw extracted text
print(result["sentences"])    # List of segmented sentences
print(result["low_confidence"])  # Low-confidence words
```

### Section 2: Direct Classification Usage

```python
from section2.classifier_agent.classifier import classify_batch

sentences = ["The dog barked.", "Because it was raining"]
results = classify_batch(sentences)
for r in results:
    print(f"{r.sentence} -> {r.category}")
    print(f"  Agent path: {r.agent_path}")
```

### Section 4: SFS Metric Usage

```python
from section4.source_fidelity import sfs, cer

ground_truth = "I gots to go"
predicted = "I got to go"

print(f"CER: {cer(ground_truth, predicted):.4f}")  # Character Error Rate
print(f"SFS: {sfs(ground_truth, predicted):.4f}")  # Source Fidelity Score
```

## Section 1: OCR Preprocessing & Extraction

### Preprocessing Steps (Task 1.1)

The preprocessing pipeline in `section1_ocr/task_1_1_preprocessing/preprocessing.py` applies:

1. **Deskewing** (`deskew.py`): Uses `minAreaRect` to detect and correct image rotation
2. **CLAHE Contrast Enhancement** (`contrast.py`): Improves faint ink visibility
3. **Median Denoising** (`denoise.py`): Reduces sensor noise and paper texture

**Note**: Binarization and morphological operations are intentionally disabled for handwriting to preserve stroke topology and avoid character fusion.

### OCR Engines (Task 1.2)

Three OCR engine wrappers are available:

| Engine | File | Model |
|--------|------|-------|
| Doctr | `doctr_engine.py` | DB-ResNet50 + PARSeq |
| PaddleOCR | `paddleocr.py` | PaddleOCR (supports GPU) |
| Azure | `microsoftocr.py` | Azure Computer Vision Read API |

### Pipeline Features

- Automatic preprocessing integration
- Rule-based sentence segmentation using regex
- Metadata filtering (dates, page numbers, titles)
- Low-confidence region flagging

## Section 2: Two-Agent Classification

### Agent Architecture

The classification pipeline uses two LLM agents orchestrated in `section2/classifier_agent/classifier.py`:

1. **Classifier Agent** (`classifier_agent_prompt.md`): Classifies sentences into 5 categories:
   - **Simple**: Single independent clause
   - **Compound**: Two+ independent clauses joined by coordination
   - **Complex**: Independent + dependent clause via subordination
   - **Compound-Complex**: Both compound and complex features
   - **Incomplete**: Fragmentary, missing components

2. **Embedded Sentence Agent** (`embedded_sentence_agent_prompt.md`): Extracts recoverable clauses from Incomplete sentences

### Key Features

- **Batch Processing**: Classifier processes all sentences in one API call
- **Selective Routing**: Embedded Agent called only for Incomplete sentences
- **Exponential Backoff**: Automatic retry on rate-limit errors (429)
- **Thread Safety**: Shared OpenAI client guarded by `threading.Lock`
- **Agent Path Tracking**: Full audit trail of which agents processed each sentence

### ClassificationResult Dataclass

```python
@dataclass
class ClassificationResult:
    sentence: str                    # Original sentence
    category: str                    # One of 5 categories
    reasoning: str                   # LLM explanation
    agent_path: List[str]            # ["classifier"] or ["classifier", "embedded"]
    embedded_sentences: Optional[List[Dict]]  # Extracted sentences (if Incomplete)
    primary_embedding_type: Optional[str]     # Type of primary embedded sentence
```

## Section 3: System Design & Model Lifecycle

### Architecture Diagram

```
[REST API] → [Task Queue] → [OCR Worker]
                                   ↓
                          [Preprocessing] → [OCR Engine]
                                   ↓
                        [Sentence Segmentation]
                                   ↓
                      [Classifier Agent (batch)]
                                   ├─→ [Storage] (Simple/Compound/Complex)
                                   └─→ [Embedded Agent] (Incomplete)
                                               ↓
                                          [Storage]
```

### Failure Points & Recovery

1. **LLM Rate-Limit/Outage**:
   - Detection: HTTP 429 or 5xx errors
   - Recovery: Circuit breaker, exponential backoff, fallback to cached model

2. **OCR Quality Degradation**:
   - Detection: Median confidence drop monitoring
   - Recovery: Automatic engine fallback (Doctr → Paddle or Azure)

### Migration Plan (90-Day)

1. **Week 1-2**: Benchmark candidate models on 200-sentence dev set
2. **Week 3**: Integration testing with new model
3. **Week 4**: 1% canary rollout
4. **Week 5-6**: Gradual rollout (10% → 100%)
5. **Week 7-8**: Embedded Agent migration

## Section 4: Bonus Tasks

### Task 4.1: Source-Fidelity Score (SFS)

The SFS metric in `section4/source_fidelity.py` measures verbatim preservation:

- **Range**: 0.0 to 1.0 (higher = better fidelity)
- **Key Feature**: Heavily penalises normalisation of non-standard forms (e.g., "gots" → "got")
- **Non-standard tokens penalised**: gots, wanna, finna, yall, aint, gonna, lemme, kinda, sorta, colour, centre, theatre

### Task 4.2: Hybrid OCR Fallback

Proposal for selective LLM fallback on low-confidence OCR regions:

- **Threshold**: 15th percentile of per-region confidence
- **Guardrails**: Explicit prompt forbidding correction; discard if >30% char diff
- **Rate limit**: Max 5 LLM calls per minute

## API Keys

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Classifier & Embedded agents (Section 2) |
| `AZURE_COMPUTER_VISION_ENDPOINT` | Optional Azure OCR engine |
| `AZURE_COMPUTER_VISION_KEY` | Azure authentication |
| `GOOGLE_API_KEY` | Gemini text correction (Section 1 demo) |

**Security Note**: Never commit real API keys. Use `.env` files and add them to `.gitignore`.

## Testing

### Section 2 Tests

```bash
pytest section2/classifier_agent/tests/test_classifier.py -v
```

Tests include:
- Normal batch processing (no Incompletes)
- Incomplete routing to Embedded Agent
- Embedded Agent with/without embedded sentences
- Rate limit retry
- Missing items retry
- Thread safety

### Section 1 Tests

```bash
pytest section1_ocr/task_1_2_ocr_pipeline/tests/test_ocr_pipeline.py -m doctr -v
```

### Section 4 Tests

```bash
pytest section4_bonus/task_4_1_sfs_metric/tests/test_sfs.py -v
```

## Troubleshooting

### Common Issues

1. **"OPENAI_API_KEY environment variable not set"**
   - Ensure `.env` file exists with valid API key
   - Run `source .env` or export directly

2. **Doctr model download failures**
   - Check internet connection
   - Models are downloaded on first run (~500MB)

3. **PaddleOCR GPU issues**
   - Install appropriate CUDA/cuDNN versions
   - Or run with CPU-only mode

4. **Low OCR accuracy on handwriting**
   - Ensure preprocessing is enabled
   - Check image quality (300 DPI recommended)
   - Consider trying different OCR engines

## Deliverables Checklist

- [x] Section 1: Preprocessing steps + 3 OCR engine files + tests
- [x] Section 2: 2 agent prompts + 5 misclassification examples + 2 incomplete examples + `classifier.py` + tests + error analysis
- [x] Section 3: Architecture design + deprecation plan + fidelity essay
- [x] Section 4: SFS metric code + hybrid OCR fallback proposal