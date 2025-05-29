#!/usr/bin/env python3
"""
FakeNews Detector - Model Training Script
=========================================

This script handles the training of the fake news detection model with proper
data preprocessing, feature engineering, and model validation.

Best Practices Implemented:
- Comprehensive data cleaning and preprocessing
- Advanced feature engineering
- Cross-validation for robust evaluation
- Model persistence for production use
- Logging and error handling
"""

import pandas as pd
import numpy as np
import re
import string
import joblib
import os
import logging
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class NewsDataProcessor:
    """Handles data loading, cleaning, and preprocessing"""
    
    def __init__(self):
        self.stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
            'before', 'after', 'above', 'below', 'between', 'among', 'is', 'are',
            'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does',
            'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can'
        ])
    
    def load_datasets(self):
        """Load and combine true and fake news datasets"""
        logger.info("Loading datasets...")
        
        try:
            # Load true news data
            true_df = pd.read_csv('dataset/true.csv')
            logger.info(f"Loaded {len(true_df)} true news articles")
            
            # Load fake news data  
            fake_df = pd.read_csv('dataset/Fake.csv')
            logger.info(f"Loaded {len(fake_df)} fake news articles")
            
            # Standardize column names and combine text
            true_df['text'] = true_df['content'].fillna('') + ' ' + true_df['title'].fillna('')
            true_df['label'] = 1  # True = 1
            
            fake_df['text'] = fake_df['text'].fillna('') + ' ' + fake_df['title'].fillna('')
            fake_df['label'] = 0  # Fake = 0
            
            # Combine datasets
            df = pd.concat([
                true_df[['text', 'label']],
                fake_df[['text', 'label']]
            ], ignore_index=True)
            
            logger.info(f"Combined dataset: {len(df)} total articles")
            logger.info(f"True news: {sum(df['label'] == 1)} articles")
            logger.info(f"Fake news: {sum(df['label'] == 0)} articles")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading datasets: {str(e)}")
            raise
    
    def clean_text(self, text):
        """Comprehensive text cleaning"""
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
        text = re.sub(r'!{2,}', ' MULTIPLE_EXCLAMATION ', text)
        text = re.sub(r'\?{2,}', ' MULTIPLE_QUESTION ', text)
        text = re.sub(r'\.{3,}', ' ELLIPSIS ', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.!?]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_features(self, df):
        """Extract statistical and linguistic features"""
        logger.info("Extracting linguistic features...")
        
        features = pd.DataFrame(index=df.index)
        
        # Basic text statistics
        features['text_length'] = df['text_clean'].str.len()
        features['word_count'] = df['text_clean'].str.split().str.len()
        features['sentence_count'] = df['text_clean'].str.count(r'[.!?]+') + 1
        features['avg_word_length'] = features['text_length'] / features['word_count']
        features['avg_sentence_length'] = features['word_count'] / features['sentence_count']
        
        # Punctuation analysis
        features['exclamation_count'] = df['text_clean'].apply(lambda x: x.count('!'))
        features['question_count'] = df['text_clean'].apply(lambda x: x.count('?'))
        features['period_count'] = df['text_clean'].apply(lambda x: x.count('.'))
        features['comma_count'] = df['text_clean'].apply(lambda x: x.count(','))
        
        # Case analysis
        features['uppercase_count'] = df['text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()))
        features['uppercase_ratio'] = features['uppercase_count'] / features['text_length']
        
        # Special tokens
        features['url_count'] = df['text_clean'].apply(lambda x: x.count('URL'))
        features['email_count'] = df['text_clean'].apply(lambda x: x.count('EMAIL'))
        features['number_count'] = df['text_clean'].apply(lambda x: x.count('NUMBER'))
        features['mention_count'] = df['text_clean'].apply(lambda x: x.count('MENTION'))
        features['hashtag_count'] = df['text_clean'].apply(lambda x: x.count('HASHTAG'))
        
        # Readability indicators
        features['complex_words'] = df['text_clean'].apply(
            lambda x: len([word for word in str(x).split() if len(word) > 7])
        )
        features['complex_word_ratio'] = features['complex_words'] / features['word_count']
        
        # Sentiment-related keywords
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'positive', 'success']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'negative', 'failure']
        extreme_words = ['shocking', 'unbelievable', 'incredible', 'outrageous', 'breaking', 'urgent', 'immediate']
        
        features['positive_word_count'] = df['text_clean'].apply(
            lambda x: sum(word in str(x).lower() for word in positive_words)
        )
        features['negative_word_count'] = df['text_clean'].apply(
            lambda x: sum(word in str(x).lower() for word in negative_words)
        )
        features['extreme_word_count'] = df['text_clean'].apply(
            lambda x: sum(word in str(x).lower() for word in extreme_words)
        )
        
        # Fill NaN values
        features = features.fillna(0)
        
        # Handle infinite values
        features = features.replace([np.inf, -np.inf], 0)
        
        logger.info(f"Extracted {features.shape[1]} linguistic features")
        return features

class FakeNewsModelTrainer:
    """Handles model training, validation, and persistence"""
    
    def __init__(self):
        self.models = {}
        self.vectorizers = {}
        self.scaler = StandardScaler()
        
    def create_ensemble_model(self):
        """Create an ensemble model with optimized hyperparameters"""
        
        # Individual models with optimized parameters
        lr_model = LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42,
            class_weight='balanced',
            solver='liblinear'
        )
        
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        nb_model = MultinomialNB(alpha=0.1)
        
        gb_model = GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        # Create ensemble
        ensemble = VotingClassifier(
            estimators=[
                ('lr', lr_model),
                ('rf', rf_model),
                ('nb', nb_model),
                ('gb', gb_model)
            ],
            voting='soft',
            n_jobs=-1
        )
        
        return ensemble
    
    def train_model(self, X_text, X_features, y):
        """Train the ensemble model with cross-validation"""
        logger.info("Starting model training...")
        
        # Split data
        X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
            X_text, X_features, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create vectorizers
        logger.info("Creating text vectorizers...")
        
        # TF-IDF vectorizer
        tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        # Character n-gram vectorizer
        char_vectorizer = TfidfVectorizer(
            analyzer='char',
            ngram_range=(2, 4),
            max_features=3000,
            min_df=2
        )
        
        # Fit vectorizers
        X_tfidf_train = tfidf_vectorizer.fit_transform(X_text_train)
        X_tfidf_test = tfidf_vectorizer.transform(X_text_test)
        
        X_char_train = char_vectorizer.fit_transform(X_text_train)
        X_char_test = char_vectorizer.transform(X_text_test)
        
        # Scale numerical features
        X_feat_train_scaled = self.scaler.fit_transform(X_feat_train)
        X_feat_test_scaled = self.scaler.transform(X_feat_test)
        
        # For Naive Bayes, we'll only use TF-IDF features (no negative values)
        X_train_nb = X_tfidf_train
        X_test_nb = X_tfidf_test
        
        # For other models, combine all features
        X_train_combined = hstack([
            X_tfidf_train,
            X_char_train,
            X_feat_train_scaled
        ])
        
        X_test_combined = hstack([
            X_tfidf_test,
            X_char_test,
            X_feat_test_scaled
        ])
        
        # Train individual models
        logger.info("Training individual models...")
        
        # Logistic Regression
        lr_model = LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42,
            class_weight='balanced',
            solver='liblinear'
        )
        lr_model.fit(X_train_combined, y_train)
        
        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        rf_model.fit(X_train_combined, y_train)
        
        # Naive Bayes (only TF-IDF features)
        nb_model = MultinomialNB(alpha=0.1)
        nb_model.fit(X_train_nb, y_train)
        
        # Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        gb_model.fit(X_train_combined, y_train)
        
        # Create custom ensemble predictor
        logger.info("Creating ensemble predictions...")
        
        # Get predictions from each model
        lr_pred_proba = lr_model.predict_proba(X_test_combined)
        rf_pred_proba = rf_model.predict_proba(X_test_combined)
        nb_pred_proba = nb_model.predict_proba(X_test_nb)
        gb_pred_proba = gb_model.predict_proba(X_test_combined)
        
        # Average the probabilities (soft voting)
        ensemble_proba = (lr_pred_proba + rf_pred_proba + nb_pred_proba + gb_pred_proba) / 4
        ensemble_pred = np.argmax(ensemble_proba, axis=1)
        
        # Evaluate ensemble
        test_accuracy = accuracy_score(y_test, ensemble_pred)
        
        # Cross-validation for individual models
        logger.info("Performing cross-validation...")
        lr_cv_scores = cross_val_score(lr_model, X_train_combined, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        rf_cv_scores = cross_val_score(rf_model, X_train_combined, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        nb_cv_scores = cross_val_score(nb_model, X_train_nb, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        gb_cv_scores = cross_val_score(gb_model, X_train_combined, y_train, cv=5, scoring='accuracy', n_jobs=-1)
        
        # Average CV scores
        cv_scores = (lr_cv_scores + rf_cv_scores + nb_cv_scores + gb_cv_scores) / 4
        
        # Log results
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"Individual model CV scores:")
        logger.info(f"  Logistic Regression: {lr_cv_scores.mean():.4f} (+/- {lr_cv_scores.std() * 2:.4f})")
        logger.info(f"  Random Forest: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")
        logger.info(f"  Naive Bayes: {nb_cv_scores.mean():.4f} (+/- {nb_cv_scores.std() * 2:.4f})")
        logger.info(f"  Gradient Boosting: {gb_cv_scores.mean():.4f} (+/- {gb_cv_scores.std() * 2:.4f})")
        logger.info(f"Ensemble CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, ensemble_pred)
        logger.info(f"Confusion Matrix:\n{cm}")
        
        # Classification report
        logger.info(f"Classification Report:\n{classification_report(y_test, ensemble_pred)}")
        
        # Store models and vectorizers
        self.models['lr'] = lr_model
        self.models['rf'] = rf_model
        self.models['nb'] = nb_model
        self.models['gb'] = gb_model
        self.vectorizers['tfidf'] = tfidf_vectorizer
        self.vectorizers['char'] = char_vectorizer
        
        # Create model info
        model_info = {
            'test_accuracy': round(test_accuracy * 100, 2),
            'cv_accuracy': round(cv_scores.mean() * 100, 2),
            'cv_std': round(cv_scores.std() * 100, 2),
            'individual_accuracies': {
                'lr': round(lr_cv_scores.mean() * 100, 2),
                'rf': round(rf_cv_scores.mean() * 100, 2),
                'nb': round(nb_cv_scores.mean() * 100, 2),
                'gb': round(gb_cv_scores.mean() * 100, 2)
            },
            'total_articles': len(y),
            'true_articles': sum(y == 1),
            'fake_articles': sum(y == 0),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_type': 'Custom Ensemble (LR + RF + NB + GB)',
            'features': 'TF-IDF + Char N-grams + Linguistic Features'
        }
        
        return model_info
    
    def save_model(self, model_info):
        """Save trained model and components"""
        logger.info("Saving trained model...")
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save individual models
        joblib.dump(self.models, 'models/ensemble_models.pkl')
        
        # Save vectorizers
        joblib.dump(self.vectorizers, 'models/vectorizers.pkl')
        
        # Save scaler
        joblib.dump(self.scaler, 'models/scaler.pkl')
        
        # Save model info
        import json
        with open('models/model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        logger.info("Model saved successfully!")

def main():
    """Main training pipeline"""
    logger.info("Starting FakeNews Detector model training...")
    
    try:
        # Initialize components
        processor = NewsDataProcessor()
        trainer = FakeNewsModelTrainer()
        
        # Load and process data
        df = processor.load_datasets()
        
        # Data quality checks
        logger.info("Performing data quality checks...")
        initial_size = len(df)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['text'], keep='first')
        logger.info(f"Removed {initial_size - len(df)} duplicate articles")
        
        # Remove very short articles (less than 50 characters)
        df = df[df['text'].str.len() >= 50]
        logger.info(f"Filtered articles with minimum length. Final dataset: {len(df)} articles")
        
        # Clean text
        logger.info("Cleaning text data...")
        df['text_clean'] = df['text'].apply(processor.clean_text)
        
        # Remove articles that became empty after cleaning
        df = df[df['text_clean'].str.len() > 10]
        logger.info(f"Final dataset after cleaning: {len(df)} articles")
        
        # Extract features
        features = processor.extract_features(df)
        
        # Prepare data for training
        X_text = df['text_clean']
        X_features = features
        y = df['label']
        
        # Train model
        model_info = trainer.train_model(X_text, X_features, y)
        
        # Save model
        trainer.save_model(model_info)
        
        logger.info("Model training completed successfully!")
        logger.info(f"Final model accuracy: {model_info['cv_accuracy']}%")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main() 