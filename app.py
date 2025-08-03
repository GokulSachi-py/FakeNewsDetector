from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from scraping import FakeNewsDetector
import os
from dotenv import load_dotenv

# Load environment variables (optional)
try:
    load_dotenv()
except Exception as e:
    print(f"Warning: Could not load .env file: {e}")

app = Flask(__name__)
CORS(app)

# Initialize the detector with environment variables
api_key = os.getenv('GOOGLE_API_KEY')
cse_id = os.getenv('GOOGLE_CSE_ID')

if not api_key or not cse_id:
    print("❌ ERROR: API credentials not found in environment variables!")
    print("Please set up your .env file with GOOGLE_API_KEY and GOOGLE_CSE_ID")
    exit(1)

detector = FakeNewsDetector(api_key, cse_id)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_article():
    try:
        data = request.get_json()
        url = data.get('url')
        
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        
        # Analyze the article
        results = detector.detect_fake_news(url)
        
        if not results:
            return jsonify({'error': 'Could not analyze the article'}), 400
        
        # Format results for JSON response
        response_data = {
            'title': results['article_data']['title'],
            'source': results['article_data']['source_domain'],
            'published_date': str(results['article_data']['publish_date']) if results['article_data']['publish_date'] else 'Unknown',
            'authors': results['article_data']['authors'],
            'verdict': results['verdict'],
            'fake_probability': results['fake_probability'],
            'indicators': results['fake_news_indicators'],
            'similar_articles': results['similar_articles'][:5],  # Limit to 5
            'content_features': results['content_features']
        }
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000) 