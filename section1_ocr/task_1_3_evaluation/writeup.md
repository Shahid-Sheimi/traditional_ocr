# Evaluation Writeup (Task 1.3)

**Composite**: `0.3·(1−CER) + 0.4·(1−WER) + 0.3·Sent_F1`. Balances character accuracy, word ordering, and sentence-boundary recovery.

**Limitations**: CER/WER treat all substitutions equally. Normalising "gots"→"got" costs the same as a random OCR glitch. Verbatim transcription must preserve intentional non-standard spellings; standard metrics cannot distinguish.

**Additional metric: Source-Fidelity Score (SFS)**. SFS doubles penalty when a known non-standard token is replaced by its standard equivalent. This directly measures preservation of the author's lexical choices, which CER/WER miss. Standard metrics insufficient because they reward fluency over fidelity, encouraging silent correction of intentional variation.

Implementation in `section4/source_fidelity.py`. Composite weights capture overall quality; SFS fills the fidelity blind spot.