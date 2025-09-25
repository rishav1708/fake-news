"""
Data loading and preprocessing module for fake news detection.
"""

import pandas as pd
import numpy as np
import re
import string
from typing import Tuple, Optional
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import logging

# Download NLTK data on first run
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

logger = logging.getLogger(__name__)


class DataLoader:
    """Class for loading and preprocessing fake news data."""
    
    def __init__(self, config: dict):
        self.config = config
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
    
    def load_train_data(self) -> pd.DataFrame:
        """Load training data from CSV file."""
        train_path = f"{self.config['data']['raw_dir']}/{self.config['data']['train_file']}"
        try:
            df = pd.read_csv(train_path)
            logger.info(f"Loaded training data: {df.shape[0]} samples")
            return df
        except FileNotFoundError:
            logger.error(f"Training file not found at {train_path}")
            raise
    
    def load_test_data(self) -> pd.DataFrame:
        """Load test data from CSV file."""
        test_path = f"{self.config['data']['raw_dir']}/{self.config['data']['test_file']}"
        try:
            df = pd.read_csv(test_path)
            logger.info(f"Loaded test data: {df.shape[0]} samples")
            return df
        except FileNotFoundError:
            logger.error(f"Test file not found at {test_path}")
            raise
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text data."""
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to string if not already
        text = str(text)
        
        # Convert to lowercase
        if self.config['preprocessing']['lowercase']:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation
        if self.config['preprocessing']['remove_punctuation']:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove numbers
        if self.config['preprocessing']['remove_numbers']:
            text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords
        if self.config['preprocessing']['remove_stopwords']:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Stem words (optional)
        # tokens = [self.stemmer.stem(token) for token in tokens]
        
        return ' '.join(tokens)
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features from the dataframe."""
        df = df.copy()
        
        # Fill missing values
        df['title'] = df['title'].fillna('')
        df['author'] = df['author'].fillna('')
        df['text'] = df['text'].fillna('')
        
        # Clean text columns
        if self.config['preprocessing']['use_title']:
            df['clean_title'] = df['title'].apply(self.clean_text)
        
        if self.config['preprocessing']['use_text']:
            df['clean_text'] = df['text'].apply(self.clean_text)
        
        # Combine features
        if self.config['preprocessing']['combine_features']:
            features = []
            if self.config['preprocessing']['use_title']:
                features.append('clean_title')
            if self.config['preprocessing']['use_text']:
                features.append('clean_text')
            
            df['combined_text'] = df[features].apply(
                lambda x: ' '.join(x.astype(str)), axis=1
            )
        
        # Filter out very short texts
        min_length = self.config['preprocessing']['min_text_length']
        if 'combined_text' in df.columns:
            mask = df['combined_text'].str.len() >= min_length
        else:
            mask = df['clean_text'].str.len() >= min_length
        
        filtered_df = df[mask].copy()
        logger.info(f"Filtered data: {len(filtered_df)}/{len(df)} samples remaining")
        
        return filtered_df
    
    def prepare_data(self) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Load and prepare both training and test data."""
        # Load data
        train_df = self.load_train_data()
        
        try:
            test_df = self.load_test_data()
        except FileNotFoundError:
            logger.warning("Test file not found, proceeding with training data only")
            test_df = None
        
        # Preprocess training data
        train_processed = self.create_features(train_df)
        
        # Preprocess test data if available
        test_processed = None
        if test_df is not None:
            test_processed = self.create_features(test_df)
        
        return train_processed, test_processed


def load_and_preprocess_data(config: dict) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Convenience function to load and preprocess data."""
    loader = DataLoader(config)
    return loader.prepare_data()


if __name__ == "__main__":
    # Test the data loader
    import yaml
    
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    logging.basicConfig(level=logging.INFO)
    
    train_df, test_df = load_and_preprocess_data(config)
    print(f"Training data shape: {train_df.shape}")
    if test_df is not None:
        print(f"Test data shape: {test_df.shape}")
