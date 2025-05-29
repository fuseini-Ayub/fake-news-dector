from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import nltk
import re
import string
import joblib
import os
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for the model
ensemble_model = None
simple_model = None
vectorizer = None
model_info = {}

def advanced_preprocess_text(text):
    """Advanced text preprocessing for better feature extraction"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs, emails, and mentions
    text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'@\w+', ' MENTION ', text)
    
    # Replace numbers with NUMBER token
    text = re.sub(r'\d+', ' NUMBER ', text)
    
    # Remove excessive punctuation but keep sentence structure
    text = re.sub(r'[!]{2,}', ' EXCLAMATION ', text)
    text = re.sub(r'[?]{2,}', ' QUESTION ', text)
    text = re.sub(r'[.]{3,}', ' ELLIPSIS ', text)
    
    # Remove special characters but keep important ones
    text = re.sub(r'[^a-zA-Z\s!?.]', ' ', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def extract_text_features(df):
    """Extract additional text-based features"""
    features = pd.DataFrame()
    
    # Text length features
    features['text_length'] = df['text_clean'].str.len()
    features['word_count'] = df['text_clean'].str.split().str.len()
    features['avg_word_length'] = features['text_length'] / features['word_count']
    
    # Punctuation features - use regex=False for literal string matching
    features['exclamation_count'] = df['text_clean'].str.count('!', regex=False)
    features['question_count'] = df['text_clean'].str.count('?', regex=False)
    features['uppercase_ratio'] = df['text'].str.count(r'[A-Z]') / df['text'].str.len()
    
    # Sentiment indicators - using proper regex patterns
    features['positive_words'] = df['text_clean'].str.count(r'\b(?:good|great|excellent|amazing|wonderful|fantastic)\b', case=False)
    features['negative_words'] = df['text_clean'].str.count(r'\b(?:bad|terrible|awful|horrible|worst|hate)\b', case=False)
    features['extreme_words'] = df['text_clean'].str.count(r'\b(?:shocking|unbelievable|incredible|outrageous|breaking)\b', case=False)
    
    # Additional features for better detection
    features['all_caps_words'] = df['text'].str.count(r'\b[A-Z]{2,}\b')
    features['number_count'] = df['text_clean'].str.count('NUMBER', regex=False)
    features['url_count'] = df['text_clean'].str.count('URL', regex=False)
    features['email_count'] = df['text_clean'].str.count('EMAIL', regex=False)
    
    # Fill NaN values
    features = features.fillna(0)
    
    return features

def load_and_train_advanced_model():
    """Load dataset and train an advanced ensemble model"""
    global ensemble_model, vectorizer, model_info
    
    try:
        print("Loading datasets...")
        
        # Load true news data
        true_df = pd.read_csv('dataset/true.csv')
        true_df['text'] = true_df['content'].fillna(true_df['title'])
        true_df['label'] = 1  # True = 1
        
        # Load fake news data
        fake_df = pd.read_csv('dataset/Fake.csv')
        fake_df['text'] = fake_df['text'].fillna(fake_df['title'])
        fake_df['label'] = 0  # Fake = 0
        
        # Combine datasets
        df = pd.concat([
            true_df[['text', 'label']],
            fake_df[['text', 'label']]
        ], ignore_index=True)
        
        # Advanced preprocessing
        print("Advanced text preprocessing...")
        df['text_clean'] = df['text'].apply(advanced_preprocess_text)
        
        # Remove empty texts
        df = df[df['text_clean'].str.len() > 10]
        
        print(f"Dataset size: {len(df)} articles")
        print(f"True news: {sum(df['label'] == 1)} articles")
        print(f"Fake news: {sum(df['label'] == 0)} articles")
        
        # Extract additional features
        print("Extracting text features...")
        text_features = extract_text_features(df)
        
        # Split the data
        X_text = df['text_clean']
        X_features = text_features
        y = df['label']
        
        X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
            X_text, X_features, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Advanced vectorization with multiple methods
        print("Advanced vectorization...")
        
        # TF-IDF with optimized parameters
        tfidf_vectorizer = TfidfVectorizer(
            max_features=15000,
            stop_words='english',
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        # Count vectorizer for character n-grams
        char_vectorizer = TfidfVectorizer(
            analyzer='char',
            ngram_range=(3, 5),
            max_features=5000
        )
        
        # Fit vectorizers
        X_tfidf_train = tfidf_vectorizer.fit_transform(X_text_train)
        X_tfidf_test = tfidf_vectorizer.transform(X_text_test)
        
        X_char_train = char_vectorizer.fit_transform(X_text_train)
        X_char_test = char_vectorizer.transform(X_text_test)
        
        # Combine all features
        from scipy.sparse import hstack
        X_train_combined = hstack([
            X_tfidf_train,
            X_char_train,
            StandardScaler().fit_transform(X_feat_train)
        ])
        
        X_test_combined = hstack([
            X_tfidf_test,
            X_char_test,
            StandardScaler().fit_transform(X_feat_test)
        ])
        
        # Train multiple models with hyperparameter tuning
        print("Training ensemble model...")
        
        # Optimized models
        lr_model = LogisticRegression(
            random_state=42,
            max_iter=2000,
            C=1.0,
            class_weight='balanced'
        )
        
        rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        nb_model = MultinomialNB(alpha=0.1)
        
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        # Create ensemble model
        ensemble_model = VotingClassifier(
            estimators=[
                ('lr', lr_model),
                ('rf', rf_model),
                ('nb', nb_model),
                ('gb', gb_model)
            ],
            voting='soft'
        )
        
        # Train ensemble model
        ensemble_model.fit(X_train_combined, y_train)
        
        # Evaluate model
        print("Evaluating model...")
        y_pred = ensemble_model.predict(X_test_combined)
        y_pred_proba = ensemble_model.predict_proba(X_test_combined)
        
        accuracy = accuracy_score(y_test, y_pred)
        
        # Cross-validation for robust evaluation
        cv_scores = cross_val_score(ensemble_model, X_train_combined, y_train, cv=5, scoring='accuracy')
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"Confusion Matrix:\n{cm}")
        
        # Classification report
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        model_info = {
            'accuracy': round(accuracy * 100, 2),
            'cv_accuracy': round(cv_scores.mean() * 100, 2),
            'cv_std': round(cv_scores.std() * 100, 2),
            'total_articles': len(df),
            'true_articles': sum(df['label'] == 1),
            'fake_articles': sum(df['label'] == 0),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': 'Advanced Ensemble (LR + RF + NB + GB)',
            'features': 'TF-IDF + Char N-grams + Text Features'
        }
        
        # Save models and vectorizers
        vectorizer = {
            'tfidf': tfidf_vectorizer,
            'char': char_vectorizer,
            'scaler': StandardScaler().fit(X_feat_train)
        }
        
        joblib.dump(ensemble_model, 'models/advanced_ensemble_model.pkl')
        joblib.dump(vectorizer, 'models/advanced_vectorizer.pkl')
        
        print(f"Advanced ensemble model trained successfully!")
        print(f"Test Accuracy: {accuracy:.2%}")
        print(f"Cross-validation Accuracy: {cv_scores.mean():.2%}")
        return True
        
    except Exception as e:
        print(f"Error training model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def load_saved_advanced_model():
    """Load pre-trained advanced model if available"""
    global ensemble_model, vectorizer, model_info
    
    try:
        if os.path.exists('models/advanced_ensemble_model.pkl') and os.path.exists('models/advanced_vectorizer.pkl'):
            ensemble_model = joblib.load('models/advanced_ensemble_model.pkl')
            vectorizer = joblib.load('models/advanced_vectorizer.pkl')
            
            # Load model info if available
            if os.path.exists('models/advanced_model_info.json'):
                with open('models/advanced_model_info.json', 'r') as f:
                    model_info = json.load(f)
            
            print("Pre-trained advanced ensemble model loaded successfully!")
            return True
    except Exception as e:
        print(f"Error loading saved advanced model: {str(e)}")
    
    return False

def predict_fake_news_advanced(text):
    """Advanced prediction with ensemble model"""
    global ensemble_model, vectorizer
    
    if ensemble_model is None or vectorizer is None:
        return None
    
    try:
        # Preprocess text
        cleaned_text = advanced_preprocess_text(text)
        
        # Create a DataFrame for feature extraction
        temp_df = pd.DataFrame({'text': [text], 'text_clean': [cleaned_text]})
        text_features = extract_text_features(temp_df)
        
        # Vectorize using multiple methods
        X_tfidf = vectorizer['tfidf'].transform([cleaned_text])
        X_char = vectorizer['char'].transform([cleaned_text])
        X_feat = vectorizer['scaler'].transform(text_features)
        
        # Combine features
        from scipy.sparse import hstack
        X_combined = hstack([X_tfidf, X_char, X_feat])
        
        # Predict
        prediction = ensemble_model.predict(X_combined)[0]
        probability = ensemble_model.predict_proba(X_combined)[0]
        
        # Get individual model predictions for transparency
        individual_predictions = {}
        for name, model in ensemble_model.named_estimators_.items():
            try:
                pred = model.predict(X_combined)[0]
                prob = model.predict_proba(X_combined)[0]
                individual_predictions[name] = {
                    'prediction': 'Real' if pred == 1 else 'Fake',
                    'confidence': round(max(prob) * 100, 2)
                }
            except:
                pass
        
        result = {
            'prediction': 'Real' if prediction == 1 else 'Fake',
            'confidence': round(max(probability) * 100, 2),
            'fake_probability': round(probability[0] * 100, 2),
            'real_probability': round(probability[1] * 100, 2),
            'individual_models': individual_predictions,
            'model_type': 'Advanced Ensemble'
        }
        
        return result
    
    except Exception as e:
        print(f"Error in advanced prediction: {str(e)}")
        return None

def preprocess_text(text):
    """Simple text preprocessing for fallback model"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def load_simple_fallback_model():
    """Load a simple model as fallback"""
    global simple_model, vectorizer, model_info
    
    try:
        print("Loading simple fallback model...")
        
        # Load true news data
        true_df = pd.read_csv('dataset/true.csv')
        true_df['text'] = true_df['content'].fillna(true_df['title'])
        true_df['label'] = 1  # True = 1
        
        # Load fake news data
        fake_df = pd.read_csv('dataset/Fake.csv')
        fake_df['text'] = fake_df['text'].fillna(fake_df['title'])
        fake_df['label'] = 0  # Fake = 0
        
        # Combine datasets
        df = pd.concat([
            true_df[['text', 'label']],
            fake_df[['text', 'label']]
        ], ignore_index=True)
        
        # Simple preprocessing
        print("Preprocessing text...")
        df['text_clean'] = df['text'].apply(preprocess_text)
        
        # Remove empty texts
        df = df[df['text_clean'].str.len() > 0]
        
        print(f"Dataset size: {len(df)} articles")
        print(f"True news: {sum(df['label'] == 1)} articles")
        print(f"Fake news: {sum(df['label'] == 0)} articles")
        
        # Split the data
        X = df['text_clean']
        y = df['label']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Vectorize text
        print("Vectorizing text...")
        simple_vectorizer = TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))
        X_train_tfidf = simple_vectorizer.fit_transform(X_train)
        X_test_tfidf = simple_vectorizer.transform(X_test)
        
        # Train model
        print("Training simple model...")
        simple_model = LogisticRegression(random_state=42, max_iter=1000)
        simple_model.fit(X_train_tfidf, y_train)
        
        # Evaluate model
        y_pred = simple_model.predict(X_test_tfidf)
        accuracy = accuracy_score(y_test, y_pred)
        
        model_info = {
            'accuracy': round(accuracy * 100, 2),
            'total_articles': len(df),
            'true_articles': sum(df['label'] == 1),
            'fake_articles': sum(df['label'] == 0),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': 'Simple Logistic Regression (Fallback)',
            'features': 'TF-IDF Vectorization'
        }
        
        vectorizer = simple_vectorizer
        
        print(f"Simple model trained successfully! Accuracy: {accuracy:.2%}")
        return True
        
    except Exception as e:
        print(f"Error training simple model: {str(e)}")
        return False

def predict_fake_news_simple(text):
    """Simple prediction with fallback model"""
    global simple_model, vectorizer
    
    if simple_model is None or vectorizer is None:
        return None
    
    try:
        # Preprocess text
        cleaned_text = preprocess_text(text)
        
        # Vectorize
        text_tfidf = vectorizer.transform([cleaned_text])
        
        # Predict
        prediction = simple_model.predict(text_tfidf)[0]
        probability = simple_model.predict_proba(text_tfidf)[0]
        
        result = {
            'prediction': 'Real' if prediction == 1 else 'Fake',
            'confidence': round(max(probability) * 100, 2),
            'fake_probability': round(probability[0] * 100, 2),
            'real_probability': round(probability[1] * 100, 2),
            'model_type': 'Simple Fallback'
        }
        
        return result
    
    except Exception as e:
        print(f"Error in simple prediction: {str(e)}")
        return None

@app.route('/')
def home():
    """Home page"""
    return render_template('index.html', model_info=model_info)

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze news article with advanced model"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'error': 'Please provide text to analyze'}), 400
        
        # Try advanced model first
        result = predict_fake_news_advanced(text)
        
        # If advanced model fails, use simple fallback
        if result is None:
            result = predict_fake_news_simple(text)
            if result is not None:
                result['note'] = 'Using simple fallback model (ensemble model unavailable)'
        
        if result is None:
            return jsonify({'error': 'Model not available. Please try again later.'}), 500
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/retrain', methods=['POST'])
def retrain():
    """Retrain the advanced model"""
    try:
        success = load_and_train_advanced_model()
        if success:
            # Save model info
            os.makedirs('models', exist_ok=True)
            with open('models/advanced_model_info.json', 'w') as f:
                json.dump(model_info, f)
            
            return jsonify({'message': 'Advanced model retrained successfully!', 'model_info': model_info})
        else:
            return jsonify({'error': 'Failed to retrain advanced model'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def get_stats():
    """Get model statistics"""
    return jsonify(model_info)

@app.route('/api/model-details')
def get_model_details():
    """Get detailed model information"""
    return jsonify({
        'model_info': model_info,
        'features': [
            'TF-IDF Vectorization (1-3 grams)',
            'Character N-grams (3-5 chars)',
            'Text Length Features',
            'Punctuation Analysis',
            'Sentiment Indicators',
            'Word Count Statistics'
        ],
        'algorithms': [
            'Logistic Regression',
            'Random Forest',
            'Multinomial Naive Bayes',
            'Gradient Boosting'
        ],
        'ensemble_method': 'Soft Voting Classifier'
    })

if __name__ == '__main__':
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Try to load saved advanced model, if not available train new one
    if not load_saved_advanced_model():
        print("No saved advanced model found. Training new advanced ensemble model...")
        if not load_and_train_advanced_model():
            print("Advanced model training failed. Loading simple fallback model...")
            load_simple_fallback_model()
        else:
            # Save model info
            with open('models/advanced_model_info.json', 'w') as f:
                json.dump(model_info, f)
    
    app.run(debug=True, host='0.0.0.0', port=5000) 