# Review Sentiment Portal: Analytics Features (Role 3)

**Author:** Raga

Analytics module for a product review sentiment portal, designed around the Amazon Fine Food Reviews dataset.

## Features
- **Aspect detection:** tags each review as delivery, quality, price and/or packaging (or general).
- **Dashboard:** sentiment pie chart, word cloud and top complaint areas.
- **Batch CSV processing:** cleans the data, removes blanks and duplicates, and analyses reviews in batches of 64.
- **Report download:** exports the results as an Excel-friendly CSV.

## Techniques implemented
- Text normalisation (HTML tag removal, lowercasing, whitespace cleanup)
- Rule-based, multi-label aspect detection with regular expressions
- pandas for data processing, Matplotlib and WordCloud for charts

**Note:** sentiment prediction here is a keyword-based placeholder, not a trained model. It can be replaced by passing another function to `process_csv(predict_fn=...)`.

## How to run
```bash
pip install pandas matplotlib wordcloud
python test_analytics.py
```

## Files
- `analytics.py`: analytics functions
- `test_analytics.py`: end-to-end test using 10 sample reviews
