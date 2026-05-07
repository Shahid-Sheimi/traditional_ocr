# System Design Notes

## Scalability Considerations

1. **Horizontal Scaling**: Batch processing with concurrent workers
2. **Rate Limiting**: Exponential backoff for API calls
3. **Caching**: LRU cache for repeated classifications
4. **Load Balancing**: Distribute across multiple OCR engines