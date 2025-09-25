"""
Model prediction module for fake news detection.
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import Union, List, Dict, Any

from src.models.train_baseline import BaselineModelTrainer
from src.data.load_data import DataLoader

logger = logging.getLogger(__name__)


class FakeNewsPredictor:
    """Predictor class for fake news detection."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """Initialize predictor with configuration."""
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.trainer = BaselineModelTrainer(self.config)
        self.data_loader = DataLoader(self.config)
        self.is_loaded = False
    
    def load_model(self):
        """Load the pre-trained model."""
        try:
            self.trainer.load_model()
            self.is_loaded = True
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict_text(self, text: str) -> Dict[str, Any]:
        """Predict whether a single text is fake or real news."""
        if not self.is_loaded:
            self.load_model()
        
        # Create a temporary DataFrame for processing
        temp_df = pd.DataFrame({
            'id': [0],
            'title': [''],
            'author': [''],
            'text': [text]
        })
        
        # Preprocess the text
        processed_df = self.data_loader.create_features(temp_df)
        
        # Extract features
        X = self.trainer.feature_extractor.transform(processed_df)
        
        # Make prediction
        prediction = self.trainer.model.predict(X)[0]
        probability = self.trainer.model.predict_proba(X)[0]
        
        # Format results
        result = {
            'prediction': int(prediction),
            'label': 'Real' if prediction == 1 else 'Fake',
            'confidence': float(probability[prediction]),
            'probabilities': {
                'fake': float(probability[0]),
                'real': float(probability[1])
            }
        }
        
        return result
    
    def predict_article(self, title: str = "", author: str = "", text: str = "") -> Dict[str, Any]:
        """Predict for a complete article with title, author, and text."""
        if not self.is_loaded:
            self.load_model()
        
        # Create a temporary DataFrame for processing
        temp_df = pd.DataFrame({
            'id': [0],
            'title': [title],
            'author': [author], 
            'text': [text]
        })
        
        # Preprocess the article
        processed_df = self.data_loader.create_features(temp_df)
        
        # Extract features
        X = self.trainer.feature_extractor.transform(processed_df)
        
        # Make prediction
        prediction = self.trainer.model.predict(X)[0]
        probability = self.trainer.model.predict_proba(X)[0]
        
        # Format results
        result = {
            'prediction': int(prediction),
            'label': 'Real' if prediction == 1 else 'Fake',
            'confidence': float(probability[prediction]),
            'probabilities': {
                'fake': float(probability[0]),
                'real': float(probability[1])
            },
            'input': {
                'title': title,
                'author': author,
                'text': text[:200] + "..." if len(text) > 200 else text
            }
        }
        
        return result
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict for a batch of texts."""
        if not self.is_loaded:
            self.load_model()
        
        results = []
        for text in texts:
            try:
                result = self.predict_text(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting text: {e}")
                results.append({
                    'prediction': None,
                    'label': 'Error',
                    'confidence': 0.0,
                    'probabilities': {'fake': 0.0, 'real': 0.0},
                    'error': str(e)
                })
        
        return results
    
    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for a DataFrame of articles."""
        if not self.is_loaded:
            self.load_model()
        
        # Ensure required columns exist
        required_cols = ['title', 'author', 'text']
        for col in required_cols:
            if col not in df.columns:
                df[col] = ''
        
        # Preprocess the data
        processed_df = self.data_loader.create_features(df)
        
        # Extract features
        X = self.trainer.feature_extractor.transform(processed_df)
        
        # Make predictions
        predictions = self.trainer.model.predict(X)
        probabilities = self.trainer.model.predict_proba(X)
        
        # Add predictions to dataframe
        result_df = df.copy()
        result_df['prediction'] = predictions
        result_df['label'] = ['Real' if p == 1 else 'Fake' for p in predictions]
        result_df['confidence'] = [prob[pred] for pred, prob in zip(predictions, probabilities)]
        result_df['fake_probability'] = probabilities[:, 0]
        result_df['real_probability'] = probabilities[:, 1]
        
        return result_df


def predict_article(text: str, title: str = "", author: str = "", 
                   model_path: str = None, config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Convenience function to predict a single article."""
    predictor = FakeNewsPredictor(config_path)
    predictor.load_model()
    
    return predictor.predict_article(title=title, author=author, text=text)


def main():
    """CLI interface for making predictions."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict fake news")
    parser.add_argument("--text", type=str, help="Text to predict")
    parser.add_argument("--title", type=str, default="", help="Article title")
    parser.add_argument("--author", type=str, default="", help="Article author")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    
    args = parser.parse_args()
    
    if not args.text:
        print("Please provide text to predict using --text argument")
        return
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Make prediction
    try:
        result = predict_article(
            text=args.text,
            title=args.title,
            author=args.author,
            config_path=args.config
        )
        
        print(f"\nPrediction Results:")
        print(f"Label: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Fake Probability: {result['probabilities']['fake']:.4f}")
        print(f"Real Probability: {result['probabilities']['real']:.4f}")
        
    except Exception as e:
        print(f"Error making prediction: {e}")


if __name__ == "__main__":
    main()
