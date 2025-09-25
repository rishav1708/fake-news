"""
Text feature extraction module for fake news detection.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
import logging

logger = logging.getLogger(__name__)


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract TF-IDF features from text data."""
    
    def __init__(self, config: dict):
        self.config = config
        self.vectorizer = None
        self._setup_vectorizer()
    
    def _setup_vectorizer(self):
        """Initialize the TF-IDF vectorizer with config parameters."""
        tfidf_config = self.config['tfidf']
        
        self.vectorizer = TfidfVectorizer(
            max_features=tfidf_config['max_features'],
            min_df=tfidf_config['min_df'],
            max_df=tfidf_config['max_df'],
            ngram_range=tuple(tfidf_config['ngram_range']),
            use_idf=tfidf_config['use_idf'],
            sublinear_tf=tfidf_config['sublinear_tf'],
            stop_words='english'
        )
    
    def fit(self, X, y=None):
        """Fit the TF-IDF vectorizer."""
        if isinstance(X, pd.DataFrame):
            # Use the combined text column if available
            if 'combined_text' in X.columns:
                text_data = X['combined_text']
            elif 'clean_text' in X.columns:
                text_data = X['clean_text']
            else:
                raise ValueError("No suitable text column found in DataFrame")
        else:
            text_data = X
        
        logger.info("Fitting TF-IDF vectorizer...")
        self.vectorizer.fit(text_data)
        logger.info(f"Vectorizer fitted with {len(self.vectorizer.vocabulary_)} features")
        
        return self
    
    def transform(self, X):
        """Transform text data to TF-IDF features."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            # Use the combined text column if available
            if 'combined_text' in X.columns:
                text_data = X['combined_text']
            elif 'clean_text' in X.columns:
                text_data = X['clean_text']
            else:
                raise ValueError("No suitable text column found in DataFrame")
        else:
            text_data = X
        
        logger.info("Transforming text to TF-IDF features...")
        features = self.vectorizer.transform(text_data)
        logger.info(f"Generated features shape: {features.shape}")
        
        return features
    
    def fit_transform(self, X, y=None):
        """Fit the vectorizer and transform the data."""
        return self.fit(X, y).transform(X)
    
    def get_feature_names(self):
        """Get feature names from the vectorizer."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        try:
            # For newer versions of scikit-learn
            return self.vectorizer.get_feature_names_out()
        except AttributeError:
            # For older versions of scikit-learn
            return self.vectorizer.get_feature_names()
    
    def get_top_features(self, n_features: int = 20):
        """Get top features by IDF score."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        feature_names = self.get_feature_names()
        idf_scores = self.vectorizer.idf_
        
        # Get indices of top features
        top_indices = np.argsort(idf_scores)[-n_features:][::-1]
        
        top_features = [(feature_names[i], idf_scores[i]) for i in top_indices]
        return top_features
    
    def save_vectorizer(self, filepath: str):
        """Save the fitted vectorizer to disk."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        joblib.dump(self.vectorizer, filepath)
        logger.info(f"Vectorizer saved to {filepath}")
    
    def load_vectorizer(self, filepath: str):
        """Load a fitted vectorizer from disk."""
        self.vectorizer = joblib.load(filepath)
        logger.info(f"Vectorizer loaded from {filepath}")


class AdditionalFeatureExtractor:
    """Extract additional features beyond TF-IDF."""
    
    def __init__(self, config: dict):
        self.config = config
    
    def extract_length_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract text length features."""
        features_df = pd.DataFrame()
        
        if 'text' in df.columns:
            features_df['text_length'] = df['text'].str.len()
            features_df['text_word_count'] = df['text'].str.split().str.len()
        
        if 'title' in df.columns:
            features_df['title_length'] = df['title'].str.len()
            features_df['title_word_count'] = df['title'].str.split().str.len()
        
        return features_df
    
    def extract_punctuation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract punctuation-based features."""
        features_df = pd.DataFrame()
        
        if 'text' in df.columns:
            # Count exclamation marks, question marks, etc.
            features_df['exclamation_count'] = df['text'].str.count('!')
            features_df['question_count'] = df['text'].str.count('\\?')
            features_df['caps_count'] = df['text'].str.count('[A-Z]')
        
        return features_df
    
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all additional features."""
        length_features = self.extract_length_features(df)
        punct_features = self.extract_punctuation_features(df)
        
        # Combine all features
        all_features = pd.concat([length_features, punct_features], axis=1)
        
        # Fill missing values with 0
        all_features = all_features.fillna(0)
        
        return all_features


def create_feature_pipeline(config: dict):
    """Create a complete feature extraction pipeline."""
    text_extractor = TextFeatureExtractor(config)
    additional_extractor = AdditionalFeatureExtractor(config)
    
    return text_extractor, additional_extractor


if __name__ == "__main__":
    # Test the feature extractor
    import yaml
    from src.data.load_data import load_and_preprocess_data
    
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    logging.basicConfig(level=logging.INFO)
    
    # Load sample data
    train_df, _ = load_and_preprocess_data(config)
    
    # Test feature extraction
    extractor = TextFeatureExtractor(config)
    features = extractor.fit_transform(train_df)
    
    print(f"Feature matrix shape: {features.shape}")
    print(f"Top features: {extractor.get_top_features(10)}")
