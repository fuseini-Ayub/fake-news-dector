#!/usr/bin/env python3
"""
FakeNews Detector - Web Application
==================================

This script runs the web interface for the fake news detector.
It loads the pre-trained model and provides a clean web interface for testing.

Usage:
    python run_app.py

Prerequisites:
    - Run train_model.py first to train the model
    - Trained model files should be in the models/ directory
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
import json
import re
from datetime import datetime
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model components
model = None
vectorizers = None
scaler = None
model_info = {}

def clean_text(text):
    """Clean text using the same preprocessing as training"""
    if pd.isna(text) or text == '':
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs, emails, and mentions
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' URL ', text)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'@\w+', ' MENTION ', text)
    text = re.sub(r'#\w+', ' HASHTAG ', text)
    
    # Replace numbers with token
    text = re.sub(r'\b\d+\b', ' NUMBER ', text)
    
    # Handle excessive punctuation
    text = re.sub(r'!{2,}', ' MULTIPLE_EXCLAMATION ', text, flags=re.IGNORECASE)
    text = re.sub(r'\?{2,}', ' MULTIPLE_QUESTION ', text, flags=re.IGNORECASE)
    text = re.sub(r'\.{3,}', ' ELLIPSIS ', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s\.!?]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_features(text):
    """Extract linguistic features from a single text"""
    # Create a temporary dataframe for feature extraction
    df_temp = pd.DataFrame({'text': [text], 'text_clean': [clean_text(text)]})
    
    features = {}
    
    # Basic text statistics
    features['text_length'] = len(df_temp['text_clean'].iloc[0])
    words = df_temp['text_clean'].iloc[0].split()
    features['word_count'] = len(words)
    sentences = re.split(r'[.!?]+', df_temp['text_clean'].iloc[0])
    features['sentence_count'] = len([s for s in sentences if s.strip()]) or 1
    features['avg_word_length'] = features['text_length'] / max(features['word_count'], 1)
    features['avg_sentence_length'] = features['word_count'] / features['sentence_count']
    
    # Punctuation analysis
    features['exclamation_count'] = df_temp['text_clean'].iloc[0].count('!')
    features['question_count'] = df_temp['text_clean'].iloc[0].count('?')
    features['period_count'] = df_temp['text_clean'].iloc[0].count('.')
    features['comma_count'] = df_temp['text_clean'].iloc[0].count(',')
    
    # Case analysis
    features['uppercase_count'] = sum(1 for c in text if c.isupper())
    features['uppercase_ratio'] = features['uppercase_count'] / max(len(text), 1)
    
    # Special tokens
    features['url_count'] = df_temp['text_clean'].iloc[0].count('URL')
    features['email_count'] = df_temp['text_clean'].iloc[0].count('EMAIL')
    features['number_count'] = df_temp['text_clean'].iloc[0].count('NUMBER')
    features['mention_count'] = df_temp['text_clean'].iloc[0].count('MENTION')
    features['hashtag_count'] = df_temp['text_clean'].iloc[0].count('HASHTAG')
    
    # Readability indicators
    complex_words = [word for word in words if len(word) > 7]
    features['complex_words'] = len(complex_words)
    features['complex_word_ratio'] = features['complex_words'] / max(features['word_count'], 1)
    
    # Sentiment-related keywords
    positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'positive', 'success']
    negative_words = ['bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'negative', 'failure']
    extreme_words = ['shocking', 'unbelievable', 'incredible', 'outrageous', 'breaking', 'urgent', 'immediate']
    
    text_lower = df_temp['text_clean'].iloc[0].lower()
    features['positive_word_count'] = sum(word in text_lower for word in positive_words)
    features['negative_word_count'] = sum(word in text_lower for word in negative_words)
    features['extreme_word_count'] = sum(word in text_lower for word in extreme_words)
    
    return np.array(list(features.values())).reshape(1, -1)

def load_model():
    """Load the pre-trained model and components"""
    global model, vectorizers, scaler, model_info
    
    try:
        # Check if model files exist
        if not os.path.exists('models/ensemble_models.pkl'):
            print("Error: No trained model found!")
            print("Please run 'python train_model.py' first to train the model.")
            return False
        
        # Load model components
        print("Loading pre-trained model...")
        model = joblib.load('models/ensemble_models.pkl')
        vectorizers = joblib.load('models/vectorizers.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        # Load model info
        if os.path.exists('models/model_info.json'):
            with open('models/model_info.json', 'r') as f:
                model_info = json.load(f)
        
        print("Model loaded successfully!")
        print(f"Model accuracy: {model_info.get('cv_accuracy', 'N/A')}%")
        return True
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def predict_news(text):
    """Predict whether news is fake or real"""
    global model, vectorizers, scaler
    
    if model is None or vectorizers is None or scaler is None:
        return None
    
    try:
        # Clean text
        cleaned_text = clean_text(text)
        
        if len(cleaned_text.strip()) < 10:
            return {
                'error': 'Text too short for reliable analysis. Please provide at least 50 characters.'
            }
        
        # Extract features
        text_features = extract_features(text)
        
        # Vectorize text
        X_tfidf = vectorizers['tfidf'].transform([cleaned_text])
        X_char = vectorizers['char'].transform([cleaned_text])
        
        # Scale numerical features
        X_feat_scaled = scaler.transform(text_features)
        
        # Combine features for most models
        X_combined = hstack([X_tfidf, X_char, X_feat_scaled])
        
        # For Naive Bayes, use only TF-IDF
        X_nb = X_tfidf
        
        # Get predictions from each model
        lr_pred_proba = model['lr'].predict_proba(X_combined)[0]
        rf_pred_proba = model['rf'].predict_proba(X_combined)[0]
        nb_pred_proba = model['nb'].predict_proba(X_nb)[0]
        gb_pred_proba = model['gb'].predict_proba(X_combined)[0]
        
        # Average the probabilities (ensemble)
        ensemble_proba = (lr_pred_proba + rf_pred_proba + nb_pred_proba + gb_pred_proba) / 4
        prediction = np.argmax(ensemble_proba)
        
        # Get individual model predictions for transparency
        model_predictions = {}
        
        # Map model predictions to 'REAL' or 'FAKE'
        label_map = {0: 'FAKE', 1: 'REAL'}
        
        model_predictions['logistic_regression'] = label_map[np.argmax(lr_pred_proba)]
        model_predictions['random_forest'] = label_map[np.argmax(rf_pred_proba)]
        model_predictions['naive_bayes'] = label_map[np.argmax(nb_pred_proba)]
        model_predictions['gradient_boosting'] = label_map[np.argmax(gb_pred_proba)]
        
        # Prepare the response
        result = {
            'prediction': label_map[prediction],
            'confidence': float(max(ensemble_proba)),
            'probabilities': {
                'FAKE': float(ensemble_proba[0]),
                'REAL': float(ensemble_proba[1])
            },
            'model_predictions': model_predictions
        }
        
        return result
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return {'error': f'Prediction failed: {str(e)}'}

# Routes for Multi-page Structure
@app.route('/')
def home():
    """Home page"""
    return render_template('home.html', model_info=model_info)

@app.route('/analyze')
def analyze_page():
    """Analyze page"""
    return render_template('analyze.html', model_info=model_info)

@app.route('/about')
def about_page():
    """About page"""
    return render_template('about.html', model_info=model_info)

@app.route('/stats')
def stats_page():
    """Statistics page"""
    return render_template('stats.html', model_info=model_info)

# API Endpoints
@app.route('/api/analyze', methods=['POST'])
def analyze_api():
    """API endpoint to analyze news article"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'error': 'Please provide text to analyze'}), 400
        
        if len(text) < 50:
            return jsonify({'error': 'Please provide at least 50 characters for reliable analysis'}), 400
        
        result = predict_news(text)
        
        if not result:
            return jsonify({'error': 'Model not available. Please try again later.'}), 500
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 400
            
        return jsonify(result)
        
    except Exception as e:
        print(f"API error: {str(e)}")
        return jsonify({'error': 'An unexpected error occurred'}), 500

@app.route('/api/stats')
def get_stats():
    """API endpoint to get model statistics"""
    return jsonify(model_info)

@app.route('/api/health')
def health_check():
    """API endpoint for health checking"""
    if model is None or vectorizers is None or scaler is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 503
    return jsonify({'status': 'ok', 'model_type': model_info.get('model_type', 'Unknown')})

def main():
    """Main function to run the application"""
    print("Starting Ghana News Detector web application...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Load the model
    if not load_model():
        print("Warning: Running with limited functionality")
    
    # Get port from environment variable for deployment platforms
    port = int(os.environ.get('PORT', 5000))
    
    # Run the app
    app.run(debug=False, host='0.0.0.0', port=port)

if __name__ == '__main__':
    main() 