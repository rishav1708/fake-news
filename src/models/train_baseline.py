"""
Baseline model training module using TF-IDF + Logistic Regression.
"""

import pandas as pd
import numpy as np
import yaml
import logging
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.load_data import load_and_preprocess_data
from src.features.text_features import TextFeatureExtractor

logger = logging.getLogger(__name__)


class BaselineModelTrainer:
    """Trainer for baseline TF-IDF + Logistic Regression model."""
    
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.feature_extractor = None
        self.is_trained = False
    
    def _setup_model(self):
        """Initialize the logistic regression model."""
        baseline_config = self.config['baseline']
        
        self.model = LogisticRegression(
            random_state=baseline_config['random_state'],
            max_iter=baseline_config['max_iter'],
            C=baseline_config['C'],
            penalty=baseline_config['penalty'],
            solver=baseline_config['solver']
        )
        
        logger.info("Logistic Regression model initialized")
    
    def prepare_features(self, train_df: pd.DataFrame, test_df: pd.DataFrame = None):
        """Prepare TF-IDF features for training."""
        # Initialize feature extractor
        self.feature_extractor = TextFeatureExtractor(self.config)
        
        # Fit and transform training data
        logger.info("Extracting features from training data...")
        X_train = self.feature_extractor.fit_transform(train_df)
        
        # Transform test data if provided
        X_test = None
        if test_df is not None:
            logger.info("Extracting features from test data...")
            X_test = self.feature_extractor.transform(test_df)
        
        return X_train, X_test
    
    def train(self, train_df: pd.DataFrame, val_split: bool = True):
        """Train the baseline model."""
        # Setup model
        self._setup_model()
        
        # Check if labels exist (training vs test scenario)
        if 'label' not in train_df.columns:
            raise ValueError("No 'label' column found in training data")
        
        # Prepare features
        X, _ = self.prepare_features(train_df)
        y = train_df['label'].values
        
        # Split data for validation if requested
        if val_split:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y,
                test_size=self.config['training']['test_size'],
                random_state=self.config['training']['random_state'],
                stratify=y
            )
        else:
            X_train, y_train = X, y
            X_val, y_val = None, None
        
        # Train the model
        logger.info("Training baseline model...")
        self.model.fit(X_train, y_train)
        
        # Validate if validation set exists
        if X_val is not None:
            train_score = self.model.score(X_train, y_train)
            val_score = self.model.score(X_val, y_val)
            
            logger.info(f"Training accuracy: {train_score:.4f}")
            logger.info(f"Validation accuracy: {val_score:.4f}")
        else:
            train_score = self.model.score(X_train, y_train)
            logger.info(f"Training accuracy: {train_score:.4f}")
        
        self.is_trained = True
        
        return X_val, y_val if val_split else (None, None)
    
    def cross_validate(self, train_df: pd.DataFrame):
        """Perform cross-validation on the training data."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare features
        X, _ = self.prepare_features(train_df)
        y = train_df['label'].values
        
        # Perform cross-validation
        cv_config = self.config['cv']
        cv_scores = cross_val_score(
            self.model, X, y,
            cv=cv_config['n_splits'],
            scoring='accuracy'
        )
        
        logger.info(f"Cross-validation scores: {cv_scores}")
        logger.info(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return cv_scores
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model on test data."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Log metrics
        logger.info("Model Evaluation Results:")
        for metric, value in metrics.items():
            logger.info(f"{metric.upper()}: {value:.4f}")
        
        # Classification report
        report = classification_report(y_test, y_pred)
        logger.info(f"Classification Report:\n{report}")
        
        return metrics, y_pred, y_pred_proba
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path: str = None):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'Real'], 
                   yticklabels=['Fake', 'Real'])
        plt.title('Confusion Matrix - Baseline Model')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def get_feature_importance(self, n_features: int = 20):
        \"\"\"Get most important features from the model.\"\"\"
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get feature names and coefficients
        feature_names = self.feature_extractor.get_feature_names()
        coefficients = self.model.coef_[0]
        
        # Get indices of top positive and negative features
        top_positive_idx = np.argsort(coefficients)[-n_features:][::-1]
        top_negative_idx = np.argsort(coefficients)[:n_features]
        
        top_positive = [(feature_names[i], coefficients[i]) for i in top_positive_idx]
        top_negative = [(feature_names[i], coefficients[i]) for i in top_negative_idx]
        
        return top_positive, top_negative
    
    def save_model(self):
        """Save the trained model and feature extractor."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        models_dir = Path(self.config['models']['output_dir'])
        models_dir.mkdir(exist_ok=True)
        
        # Save model
        model_path = models_dir / self.config['models']['baseline_model']
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save feature extractor
        vectorizer_path = models_dir / self.config['models']['vectorizer']
        self.feature_extractor.save_vectorizer(vectorizer_path)
        
        return model_path, vectorizer_path
    
    def load_model(self):
        """Load a pre-trained model and feature extractor."""
        models_dir = Path(self.config['models']['output_dir'])
        
        # Load model
        model_path = models_dir / self.config['models']['baseline_model']
        self.model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        
        # Load feature extractor
        self.feature_extractor = TextFeatureExtractor(self.config)
        vectorizer_path = models_dir / self.config['models']['vectorizer']
        self.feature_extractor.load_vectorizer(vectorizer_path)
        
        self.is_trained = True


def main():
    """Main training script."""
    # Load configuration
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format=config['logging']['format']
    )
    
    # Load and preprocess data
    logger.info("Loading and preprocessing data...")
    train_df, test_df = load_and_preprocess_data(config)
    
    # Initialize trainer
    trainer = BaselineModelTrainer(config)
    
    # Train model
    X_val, y_val = trainer.train(train_df, val_split=True)
    
    # Perform cross-validation
    if config['cv']['n_splits'] > 1:
        trainer.cross_validate(train_df)
    
    # Evaluate on validation set
    if X_val is not None and y_val is not None:
        metrics, y_pred, y_pred_proba = trainer.evaluate(X_val, y_val)
        
        # Plot confusion matrix
        if config['evaluation']['plot_confusion_matrix']:
            figures_dir = Path(config['reports']['figures_dir'])
            figures_dir.mkdir(parents=True, exist_ok=True)
            cm_path = figures_dir / "confusion_matrix_baseline.png"
            trainer.plot_confusion_matrix(y_val, y_pred, save_path=cm_path)
    
    # Get feature importance
    if config['evaluation']['plot_feature_importance']:
        top_pos, top_neg = trainer.get_feature_importance()
        logger.info("Top positive features (Real news indicators):")
        for feature, coef in top_pos:
            logger.info(f"  {feature}: {coef:.4f}")
        
        logger.info("Top negative features (Fake news indicators):")
        for feature, coef in top_neg:
            logger.info(f"  {feature}: {coef:.4f}")
    
    # Save model
    if config['training']['save_model']:
        trainer.save_model()
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
