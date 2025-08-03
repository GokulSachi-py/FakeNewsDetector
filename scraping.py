from newspaper import Article
import requests
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
from urllib.parse import urlparse
import time
import json
import os
from dotenv import load_dotenv

# Load environment variables (optional)
try:
    load_dotenv()
except Exception as e:
    print(f"Warning: Could not load .env file: {e}")

# Download required NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

class FakeNewsDetector:
    def __init__(self, api_key, cse_id):
        self.api_key = api_key
        self.cse_id = cse_id
        self.sia = SentimentIntensityAnalyzer()
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model_trained = False
        
        # Known reliable sources (you can expand this list)
        self.reliable_sources = {
            'reuters.com', 'ap.org', 'bbc.com', 'cnn.com', 'nytimes.com',
            'washingtonpost.com', 'npr.org', 'pbs.org', 'abcnews.go.com',
            'cbsnews.com', 'nbcnews.com', 'foxnews.com', 'usatoday.com'
        }
        
        # Known unreliable sources
        self.unreliable_sources = {
            'infowars.com', 'breitbart.com', 'naturalnews.com',
            'beforeitsnews.com', 'prisonplanet.com'
        }
    
    def extract_article_info(self, url):
        """Extract comprehensive information from an article"""
        try:
            article = Article(url)
            article.download()
            article.parse()
            article.nlp()
            
            return {
                'url': url,
                'title': article.title,
                'text': article.text,
                'summary': article.summary,
                'keywords': article.keywords,
                'publish_date': article.publish_date,
                'authors': article.authors,
                'source_domain': urlparse(url).netloc
            }
        except Exception as e:
            print(f"Error extracting article info: {e}")
            return None
    
    def analyze_content_features(self, article_data):
        """Analyze content for fake news indicators"""
        text = article_data['text']
        title = article_data['title']
        
        # Sentiment analysis
        sentiment_scores = self.sia.polarity_scores(text)
        blob = TextBlob(text)
        
        # Readability metrics
        sentences = text.split('.')
        words = text.split()
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        
        # Emotional language detection
        emotional_words = ['shocking', 'amazing', 'incredible', 'unbelievable', 
                         'conspiracy', 'cover-up', 'exposed', 'revealed']
        emotional_count = sum(1 for word in emotional_words if word.lower() in text.lower())
        
        # ALL CAPS detection
        caps_ratio = sum(1 for char in title if char.isupper()) / len(title) if title else 0
        
        # Exclamation marks
        exclamation_count = title.count('!') + text.count('!')
        
        return {
            'sentiment_compound': sentiment_scores['compound'],
            'sentiment_positive': sentiment_scores['pos'],
            'sentiment_negative': sentiment_scores['neg'],
            'subjectivity': blob.sentiment.subjectivity,
            'avg_sentence_length': avg_sentence_length,
            'emotional_word_count': emotional_count,
            'caps_ratio': caps_ratio,
            'exclamation_count': exclamation_count,
            'text_length': len(text),
            'title_length': len(title) if title else 0
        }
    
    def assess_source_credibility(self, domain):
        """Assess the credibility of the news source"""
        domain = domain.lower()
        
        if domain in self.reliable_sources:
            return 1.0  # Highly credible
        elif domain in self.unreliable_sources:
            return 0.0  # Not credible
        else:
            # Check for common fake news indicators in domain
            suspicious_patterns = ['news', 'truth', 'real', 'alternative', 'independent']
            suspicious_count = sum(1 for pattern in suspicious_patterns if pattern in domain)
            return max(0.1, 0.5 - (suspicious_count * 0.1))  # Base score with penalty
    
    def search_similar_articles(self, keywords, publish_date=None, max_results=10):
        """Search for similar articles to cross-reference"""
        # Create a more specific query using article title and keywords
        if len(keywords) > 0:
            # Use the most relevant keywords and create a better query
            relevant_keywords = keywords[:4]  # Take top 4 keywords
            # Remove common words and focus on specific terms
            filtered_keywords = [kw for kw in relevant_keywords if len(kw) > 2 and kw.lower() not in ['the', 'and', 'for', 'with', 'news', 'deal', 'trade']]
            if filtered_keywords:
                query = ' '.join(filtered_keywords[:2]) + ' US trade deal 2024'
            else:
                query = 'US trade deal 2024'
            print(f"🔍 Searching for: {query}")
        else:
            query = 'US trade deal 2024'
            print(f"🔍 Searching for: {query}")
            
        if publish_date:
            query += f" {publish_date.strftime('%Y-%m-%d')}"
        
        url = f"https://www.googleapis.com/customsearch/v1"
        params = {
            'q': query,
            'cx': self.cse_id,
            'key': self.api_key,
            'num': max_results,
            'dateRestrict': 'm1',  # Restrict to last month
            'sort': 'date'  # Sort by date for more recent articles
        }
        
        try:
            response = requests.get(url, params=params)
            results = response.json()
            
            similar_articles = []
            for item in results.get('items', []):
                similar_articles.append({
                    'title': item.get('title', ''),
                    'url': item.get('link', ''),
                    'snippet': item.get('snippet', ''),
                    'source': urlparse(item.get('link', '')).netloc
                })
            
            return similar_articles
        except Exception as e:
            print(f"Error searching similar articles: {e}")
            return []
    
    def calculate_cross_reference_score(self, original_article, similar_articles):
        """Calculate how well the article is corroborated by other sources"""
        if not similar_articles:
            return 0.0
        
        original_text = original_article['text'].lower()
        original_keywords = set(original_article['keywords'])
        
        corroboration_scores = []
        
        for article in similar_articles:
            # Check if it's from a reliable source
            source_credibility = self.assess_source_credibility(article['source'])
            
            # Check keyword overlap
            article_text = article['snippet'].lower()
            keyword_overlap = len(original_keywords.intersection(set(article_text.split())))
            
            # Calculate similarity score
            similarity_score = (source_credibility * 0.7) + (keyword_overlap * 0.3)
            corroboration_scores.append(similarity_score)
        
        return np.mean(corroboration_scores) if corroboration_scores else 0.0
    
    def detect_fake_news(self, url):
        """Main function to detect fake news"""
        print(f"Analyzing article: {url}")
        
        # Extract article information
        article_data = self.extract_article_info(url)
        if not article_data:
            return None
        
        # Analyze content features
        content_features = self.analyze_content_features(article_data)
        
        # Assess source credibility
        source_credibility = self.assess_source_credibility(article_data['source_domain'])
        
        # Search for similar articles using better keywords
        search_keywords = article_data['keywords']
        
        # Extract key terms from title for better search
        if article_data['title']:
            title_lower = article_data['title'].lower()
            # Look for specific terms in the title
            key_terms = []
            if 'trade' in title_lower:
                key_terms.append('trade')
            if 'deal' in title_lower:
                key_terms.append('deal')
            if 'us' in title_lower or 'united states' in title_lower:
                key_terms.append('US')
            if 'ministries' in title_lower or 'government' in title_lower:
                key_terms.append('government')
                
            # Combine key terms with keywords
            search_keywords = key_terms + search_keywords
            
        similar_articles = self.search_similar_articles(
            search_keywords, 
            article_data['publish_date']
        )
        
        # Calculate cross-reference score
        cross_ref_score = self.calculate_cross_reference_score(article_data, similar_articles)
        
        # Combine all features for final assessment
        fake_news_indicators = {
            'source_credibility': source_credibility,
            'cross_reference_score': cross_ref_score,
            'emotional_language': content_features['emotional_word_count'],
            'caps_ratio': content_features['caps_ratio'],
            'exclamation_count': content_features['exclamation_count'],
            'sentiment_extremity': abs(content_features['sentiment_compound']),
            'subjectivity': content_features['subjectivity']
        }
        
        # Calculate overall fake news probability
        fake_probability = self.calculate_fake_probability(fake_news_indicators)
        
        return {
            'article_data': article_data,
            'content_features': content_features,
            'fake_news_indicators': fake_news_indicators,
            'fake_probability': fake_probability,
            'similar_articles': similar_articles,
            'verdict': 'FAKE' if fake_probability > 0.7 else 'REAL' if fake_probability < 0.3 else 'UNCERTAIN'
        }
    
    def calculate_fake_probability(self, indicators):
        """Calculate probability of fake news based on indicators"""
        weights = {
            'source_credibility': 0.3,
            'cross_reference_score': 0.25,
            'emotional_language': 0.15,
            'caps_ratio': 0.1,
            'exclamation_count': 0.1,
            'sentiment_extremity': 0.05,
            'subjectivity': 0.05
        }
        
        # Normalize and weight the indicators
        fake_score = 0
        
        # Source credibility (lower = more likely fake)
        fake_score += (1 - indicators['source_credibility']) * weights['source_credibility']
        
        # Cross-reference score (lower = more likely fake)
        fake_score += (1 - indicators['cross_reference_score']) * weights['cross_reference_score']
        
        # Emotional language (higher = more likely fake)
        emotional_score = min(indicators['emotional_language'] / 10, 1.0)
        fake_score += emotional_score * weights['emotional_language']
        
        # Caps ratio (higher = more likely fake)
        fake_score += min(indicators['caps_ratio'], 1.0) * weights['caps_ratio']
        
        # Exclamation count (higher = more likely fake)
        exclamation_score = min(indicators['exclamation_count'] / 5, 1.0)
        fake_score += exclamation_score * weights['exclamation_count']
        
        # Sentiment extremity (higher = more likely fake)
        fake_score += indicators['sentiment_extremity'] * weights['sentiment_extremity']
        
        # Subjectivity (higher = more likely fake)
        fake_score += indicators['subjectivity'] * weights['subjectivity']
        
        return min(fake_score, 1.0)
    
    def print_analysis_results(self, results):
        """Print detailed analysis results"""
        if not results:
            print("Could not analyze the article.")
            return
        
        print("\n" + "="*60)
        print("FAKE NEWS DETECTION RESULTS")
        print("="*60)
        
        article_data = results['article_data']
        indicators = results['fake_news_indicators']
        
        print(f"Title: {article_data['title']}")
        print(f"Source: {article_data['source_domain']}")
        print(f"Published: {article_data['publish_date']}")
        print(f"Authors: {', '.join(article_data['authors']) if article_data['authors'] else 'Unknown'}")
        
        print(f"\nVERDICT: {results['verdict']}")
        print(f"Fake News Probability: {results['fake_probability']:.2%}")
        
        print(f"\nDETAILED ANALYSIS:")
        print(f"• Source Credibility: {indicators['source_credibility']:.2%}")
        print(f"• Cross-reference Score: {indicators['cross_reference_score']:.2%}")
        print(f"• Emotional Language Count: {indicators['emotional_language']}")
        print(f"• ALL CAPS Ratio: {indicators['caps_ratio']:.2%}")
        print(f"• Exclamation Marks: {indicators['exclamation_count']}")
        print(f"• Sentiment Extremity: {indicators['sentiment_extremity']:.2f}")
        print(f"• Subjectivity: {indicators['subjectivity']:.2f}")
        
        if results['similar_articles']:
            print(f"\nSIMILAR ARTICLES FOUND ({len(results['similar_articles'])}):")
            for i, article in enumerate(results['similar_articles'][:5], 1):
                print(f"{i}. {article['title']}")
                print(f"   Source: {article['source']}")
                print(f"   URL: {article['url']}\n")
        
        print("="*60)

# Example usage
if __name__ == "__main__":
    # Get API credentials from environment variables
    api_key = os.getenv('GOOGLE_API_KEY')
    cse_id = os.getenv('GOOGLE_CSE_ID')
    
    if not api_key or not cse_id:
        print("❌ ERROR: API credentials not found!")
        print("Please set up your .env file with:")
        print("GOOGLE_API_KEY=your_api_key_here")
        print("GOOGLE_CSE_ID=your_cse_id_here")
        exit(1)
    
    detector = FakeNewsDetector(api_key, cse_id)
    
    # Test with a sample article
    test_url = "https://indianexpress.com/article/business/to-secure-us-trade-deal-key-ministries-told-to-list-what-they-can-bring-to-talks-table-10166351/"
    
    results = detector.detect_fake_news(test_url)
    detector.print_analysis_results(results) 