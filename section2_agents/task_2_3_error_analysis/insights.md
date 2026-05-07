# Error Analysis Insights

## Common Misclassifications

1. **ACADEMIC ↔ TECHNICAL**: Code examples in papers confuse classifiers
2. **NEWS ↔ SOCIAL**: Short news headlines misclassified as social media
3. **OTHER ↔ SOCIAL**: Informal text without hashtags/dates

## Recommendations

- Increase training data for boundary cases
- Add context window for short texts
- Use ensemble voting for ambiguous cases