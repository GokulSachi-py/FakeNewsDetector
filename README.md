# Fake News Detector

A comprehensive fake news detection system that analyzes news articles for authenticity and credibility using multiple indicators including content analysis, source credibility, and cross-referencing.

## Features

### 🔍 **Content Analysis**
- Sentiment analysis and emotional language detection
- Readability metrics and writing style analysis
- ALL CAPS and exclamation mark detection
- Subjectivity vs objectivity assessment

### 🏛️ **Source Credibility**
- Database of known reliable and unreliable sources
- Domain analysis for suspicious patterns
- Author verification and reputation scoring

### 🔗 **Cross-Referencing**
- Google Custom Search integration to find similar articles
- Corroboration scoring based on multiple sources
- Temporal analysis of news spread

### 🤖 **Machine Learning Ready**
- Feature extraction for ML model training
- Ensemble classification capabilities
- Extensible architecture for model improvements

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/GokulSachi-py/FakeNewsDetector
cd fake-news-detector
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env file with your API credentials
# GOOGLE_API_KEY=your_api_key_here
# GOOGLE_CSE_ID=your_custom_search_engine_id
```

3. **Set up Google API credentials**
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a new project or select existing one
   - Enable Custom Search API
   - Create API credentials
   - Set up Custom Search Engine at [Google Programmable Search Engine](https://programmablesearchengine.google.com/)
   - Create a `.env` file in the project root:
```bash
# Create .env file
GOOGLE_API_KEY=your_api_key_here
GOOGLE_CSE_ID=your_custom_search_engine_id
```

## Usage

### Command Line Interface
```python
from scraping import FakeNewsDetector

# Initialize detector (uses environment variables from .env)
detector = FakeNewsDetector(api_key=os.getenv('GOOGLE_API_KEY'), cse_id=os.getenv('GOOGLE_CSE_ID'))

# Analyze an article
url = "https://example.com/news-article"
results = detector.detect_fake_news(url)
detector.print_analysis_results(results)
```

### Web Interface
```bash
python app.py
```
Then open `http://localhost:5000` in your browser.

## How It Works

### 1. **Article Extraction**
- Downloads and parses the article using `newspaper3k`
- Extracts title, text, authors, publish date, and keywords
- Performs NLP processing for keyword extraction

### 2. **Content Analysis**
- **Sentiment Analysis**: Uses VADER sentiment analyzer to detect emotional language
- **Readability Metrics**: Analyzes sentence length, complexity
- **Emotional Language**: Detects sensationalist words like "shocking", "amazing", "conspiracy"
- **Visual Indicators**: ALL CAPS titles, excessive exclamation marks

### 3. **Source Credibility Assessment**
- **Known Sources**: Database of reliable (Reuters, AP, BBC) and unreliable sources
- **Domain Analysis**: Checks for suspicious patterns in domain names
- **Author Verification**: Analyzes author credibility and history

### 4. **Cross-Referencing**
- Searches for similar articles using Google Custom Search
- Analyzes corroboration from multiple sources
- Calculates cross-reference score based on source credibility and content similarity

### 5. **Final Assessment**
- Combines all indicators with weighted scoring
- Provides probability of fake news (0-100%)
- Gives verdict: REAL, FAKE, or UNCERTAIN

## Configuration

### Reliable Sources Database
Add more reliable sources to `reliable_sources` in the `FakeNewsDetector` class:
```python
self.reliable_sources = {
    'reuters.com', 'ap.org', 'bbc.com', 'cnn.com', 'nytimes.com',
    # Add more sources here
}
```

### Unreliable Sources Database
Add known fake news sources:
```python
self.unreliable_sources = {
    'infowars.com', 'breitbart.com', 'naturalnews.com',
    # Add more sources here
}
```

### Feature Weights
Adjust the importance of different indicators in `calculate_fake_probability()`:
```python
weights = {
    'source_credibility': 0.3,      # 30% weight
    'cross_reference_score': 0.25,  # 25% weight
    'emotional_language': 0.15,     # 15% weight
    # ... adjust as needed
}
```

## API Endpoints

### POST /analyze
Analyzes a news article URL for fake news indicators.

**Request:**
```json
{
    "url": "https://example.com/news-article"
}
```

**Response:**
```json
{
    "title": "Article Title",
    "source": "example.com",
    "published_date": "2024-01-15",
    "authors": ["Author Name"],
    "verdict": "REAL",
    "fake_probability": 0.15,
    "indicators": {
        "source_credibility": 0.9,
        "cross_reference_score": 0.8,
        "emotional_language": 2,
        "caps_ratio": 0.1,
        "exclamation_count": 1,
        "sentiment_extremity": 0.3,
        "subjectivity": 0.4
    },
    "similar_articles": [...],
    "content_features": {...}
}
```

## Extending the System

### Adding New Indicators
1. Add feature extraction in `analyze_content_features()`
2. Include in `fake_news_indicators` dictionary
3. Add weight in `calculate_fake_probability()`

### Machine Learning Integration
The system is designed to work with ML models:
```python
# Train on labeled dataset
X = extract_features(articles)
y = labels  # 0 for real, 1 for fake
model.fit(X, y)

# Predict on new articles
prediction = model.predict([article_features])
```

### Database Integration
For production use, consider adding:
- PostgreSQL for article storage
- Redis for caching
- Elasticsearch for full-text search

## Limitations

1. **API Rate Limits**: Google Custom Search has daily quotas
2. **Source Database**: Requires manual maintenance of reliable/unreliable source lists
3. **Language Support**: Currently optimized for English content
4. **Context Understanding**: May miss nuanced fake news techniques

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [Newspaper3k](https://github.com/codelucas/newspaper) for article extraction
- [NLTK](https://www.nltk.org/) for NLP processing
- [TextBlob](https://textblob.readthedocs.io/) for sentiment analysis
- [Google Custom Search API](https://developers.google.com/custom-search) for cross-referencing 
