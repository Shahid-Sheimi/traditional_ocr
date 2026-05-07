# CI Metric Design

## Metrics to Track

| Metric | Threshold | Alert |
|--------|-----------|-------|
| CER | < 5% | Warning at 10% |
| WER | < 10% | Warning at 15% |
| F1 Score | > 0.85 | Warning at 0.75 |
| Latency | < 2s | Warning at 5s |

## Integration Tests
- Run on sample documents nightly
- Compare against gold standard
- Fail build if metrics degrade