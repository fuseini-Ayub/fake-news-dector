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

from flask import Flask, render_template, request, jsonify, make_response
import pandas as pd
import numpy as np
import joblib
import os
import json
import re
from datetime import datetime
from scipy.sparse import hstack
import warnings
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, black, white
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.pdfgen import canvas
from reportlab.lib import colors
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

def generate_analysis_pdf(analysis_data, news_text):
    """Generate a professional PDF report of the analysis results"""
    
    # Create a BytesIO buffer to hold the PDF
    from io import BytesIO
    buffer = BytesIO()
    
    # Create the PDF document
    doc = SimpleDocTemplate(buffer, pagesize=A4, 
                          rightMargin=72, leftMargin=72, 
                          topMargin=72, bottomMargin=18)
    
    # Define custom styles
    styles = getSampleStyleSheet()
    
    # Title style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=HexColor('#1e40af')
    )
    
    # Subtitle style
    subtitle_style = ParagraphStyle(
        'CustomSubtitle',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=20,
        textColor=HexColor('#374151')
    )
    
    # Body style
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        fontSize=11,
        spaceAfter=12,
        alignment=TA_LEFT
    )
    
    # Header style
    header_style = ParagraphStyle(
        'CustomHeader',
        parent=styles['Heading3'],
        fontSize=14,
        spaceAfter=10,
        textColor=HexColor('#1e40af')
    )
    
    # Build the PDF content
    story = []
    
    # Title
    story.append(Paragraph("Ghana News Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Report metadata
    current_time = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    story.append(Paragraph(f"<b>Generated:</b> {current_time}", body_style))
    story.append(Paragraph(f"<b>Model:</b> {model_info.get('model_type', 'Advanced Ensemble')}", body_style))
    story.append(Paragraph(f"<b>Model Accuracy:</b> {model_info.get('cv_accuracy', 'N/A')}%", body_style))
    story.append(Spacer(1, 20))
    
    # Analysis Summary
    story.append(Paragraph("Analysis Summary", subtitle_style))
    
    # Prediction result with color coding
    prediction = analysis_data.get('prediction', 'UNKNOWN')
    confidence = analysis_data.get('confidence', 0)
    
    if prediction == 'REAL':
        result_color = '#059669'  # Green
        result_text = "REAL GHANA NEWS"
    else:
        result_color = '#dc2626'  # Red
        result_text = "FAKE GHANA NEWS"
    
    story.append(Paragraph(f"<b>Final Prediction:</b> <font color='{result_color}'>{result_text}</font>", body_style))
    story.append(Paragraph(f"<b>Confidence Level:</b> {confidence:.2f}%", body_style))
    story.append(Spacer(1, 15))
    
    # Probability breakdown
    story.append(Paragraph("Probability Breakdown", header_style))
    
    probabilities = analysis_data.get('probabilities', {})
    real_prob = probabilities.get('REAL', 0) * 100
    fake_prob = probabilities.get('FAKE', 0) * 100
    
    # Create probability table
    prob_data = [
        ['Category', 'Probability', 'Percentage'],
        ['Real News', f"{real_prob:.2f}%", f"{real_prob:.1f}%"],
        ['Fake News', f"{fake_prob:.2f}%", f"{fake_prob:.1f}%"]
    ]
    
    prob_table = Table(prob_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1e40af')),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), HexColor('#f8fafc')),
        ('GRID', (0, 0), (-1, -1), 1, black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
    ]))
    
    story.append(prob_table)
    story.append(Spacer(1, 20))
    
    # Individual Model Results
    model_predictions = analysis_data.get('model_predictions', {})
    if model_predictions:
        story.append(Paragraph("Individual Model Predictions", header_style))
        
        model_data = [['Model', 'Prediction', 'Status']]
        for model_name, prediction in model_predictions.items():
            model_display = model_name.replace('_', ' ').title()
            status = "Verified" if prediction == "REAL" else "Suspicious"
            model_data.append([model_display, prediction, status])
        
        model_table = Table(model_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
        model_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#374151')),
            ('TEXTCOLOR', (0, 0), (-1, 0), white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), HexColor('#f9fafb')),
            ('GRID', (0, 0), (-1, -1), 1, black),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
        ]))
        
        story.append(model_table)
        story.append(Spacer(1, 20))
    
    # News Article Text
    story.append(Paragraph("Analyzed News Article", header_style))
    
    # Truncate text if too long for PDF
    display_text = news_text
    if len(news_text) > 2000:
        display_text = news_text[:2000] + "... [Article truncated for PDF display]"
    
    # Split text into paragraphs for better formatting
    paragraphs = display_text.split('\n\n')
    for para in paragraphs:
        if para.strip():
            story.append(Paragraph(para.strip(), body_style))
            story.append(Spacer(1, 6))
    
    story.append(Spacer(1, 20))
    
    # Footer information
    story.append(Paragraph("Report Information", header_style))
    story.append(Paragraph("This analysis was performed using an advanced ensemble machine learning model trained on Ghanaian news data.", body_style))
    story.append(Paragraph("The model combines multiple algorithms including Logistic Regression, Random Forest, Naive Bayes, and Gradient Boosting for enhanced accuracy.", body_style))
    story.append(Paragraph("For more information about the model and methodology, visit our website.", body_style))
    story.append(Spacer(1, 20))
    
    # Disclaimer
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=9,
        textColor=HexColor('#6b7280'),
        alignment=TA_CENTER,
        spaceAfter=12
    )
    
    story.append(Paragraph("DISCLAIMER: This analysis is provided for informational purposes only. The results should not be considered as definitive proof of news authenticity. Always verify information through multiple reliable sources.", disclaimer_style))
    
    # Build PDF
    doc.build(story)
    
    # Get the PDF data
    pdf_data = buffer.getvalue()
    buffer.close()
    
    return pdf_data

@app.route('/api/export-pdf', methods=['POST'])
def export_analysis_pdf():
    """API endpoint to export analysis results as PDF"""
    try:
        data = request.get_json()
        analysis_data = data.get('analysis_data', {})
        news_text = data.get('news_text', '')
        
        if not analysis_data or not news_text:
            return jsonify({'error': 'Missing analysis data or news text'}), 400
        
        # Generate PDF
        pdf_data = generate_analysis_pdf(analysis_data, news_text)
        
        # Create response
        response = make_response(pdf_data)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = f'attachment; filename="ghana_news_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf"'
        
        return response
        
    except Exception as e:
        print(f"PDF generation error: {str(e)}")
        return jsonify({'error': 'Failed to generate PDF report'}), 500

def main():
    """Main function to run the application"""
    print("Starting FakeNews Detector web application...")
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Load the model
    if not load_model():
        print("Warning: Running with limited functionality")
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == '__main__':
    main() 