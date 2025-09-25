"""
Model evaluation module for fake news detection.
"""

import pandas as pd
import numpy as np
import yaml
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)

from src.models.train_baseline import BaselineModelTrainer
from src.data.load_data import load_and_preprocess_data

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Class for evaluating fake news detection models."""
    
    def __init__(self, config: dict):
        self.config = config
        self.figures_dir = Path(config['reports']['figures_dir'])
        self.figures_dir.mkdir(parents=True, exist_ok=True)
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate comprehensive evaluation metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def print_metrics(self, metrics: dict):
        """Print evaluation metrics in a formatted way."""
        logger.info("Model Evaluation Metrics:")
        logger.info("=" * 40)
        for metric, value in metrics.items():
            logger.info(f"{metric.upper()}: {value:.4f}")
        logger.info("=" * 40)
    
    def plot_confusion_matrix(self, y_true, y_pred, title="Confusion Matrix", save_name="confusion_matrix.png"):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'Real'], 
                   yticklabels=['Fake', 'Real'])
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        # Add percentages
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                plt.text(j + 0.5, i + 0.7, f'({cm[i,j]/total:.2%})', 
                        ha='center', va='center', fontsize=10, color='red')
        
        save_path = self.figures_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
        plt.show()
        
        return cm
    
    def plot_roc_curve(self, y_true, y_pred_proba, title="ROC Curve", save_name="roc_curve.png"):
        """Plot and save ROC curve."""
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
        
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = self.figures_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curve saved to {save_path}")
        plt.show()
        
        return fpr, tpr, auc_score
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, title="Precision-Recall Curve", save_name="pr_curve.png"):
        """Plot and save precision-recall curve."""
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label='PR Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = self.figures_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Precision-Recall curve saved to {save_path}")
        plt.show()
        
        return precision, recall, thresholds
    
    def plot_feature_importance(self, trainer: BaselineModelTrainer, n_features=20, save_name="feature_importance.png"):
        """Plot feature importance for the baseline model."""
        top_positive, top_negative = trainer.get_feature_importance(n_features)
        
        # Combine features
        features = []
        importances = []
        colors = []
        
        for feature, importance in top_positive:
            features.append(feature)
            importances.append(importance)
            colors.append('green')
        
        for feature, importance in top_negative:
            features.append(feature)
            importances.append(abs(importance))  # Use absolute value for plotting
            colors.append('red')
        
        # Create horizontal bar plot
        plt.figure(figsize=(12, 8))
        y_pos = np.arange(len(features))
        
        bars = plt.barh(y_pos, importances, color=colors, alpha=0.7)
        
        plt.yticks(y_pos, features)
        plt.xlabel('Feature Importance (Absolute Coefficient Value)')
        plt.title('Most Important Features for Fake News Detection')
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add legend
        import matplotlib.patches as mpatches
        green_patch = mpatches.Patch(color='green', alpha=0.7, label='Real News Indicators')
        red_patch = mpatches.Patch(color='red', alpha=0.7, label='Fake News Indicators')
        plt.legend(handles=[green_patch, red_patch])
        
        plt.tight_layout()
        
        save_path = self.figures_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
        plt.show()
    
    def plot_prediction_distribution(self, y_pred_proba, y_true, save_name="prediction_distribution.png"):
        """Plot distribution of prediction probabilities."""
        plt.figure(figsize=(12, 5))
        
        # Plot for fake news (label = 0)
        plt.subplot(1, 2, 1)
        fake_probs = y_pred_proba[y_true == 0]
        plt.hist(fake_probs, bins=20, alpha=0.7, color='red', label='Fake News')
        plt.xlabel('Predicted Probability (Real)')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution for Fake News')
        plt.grid(True, alpha=0.3)
        
        # Plot for real news (label = 1)
        plt.subplot(1, 2, 2)
        real_probs = y_pred_proba[y_true == 1]
        plt.hist(real_probs, bins=20, alpha=0.7, color='green', label='Real News')
        plt.xlabel('Predicted Probability (Real)')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution for Real News')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        save_path = self.figures_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Prediction distribution plot saved to {save_path}")
        plt.show()
    
    def generate_classification_report(self, y_true, y_pred, save_name="classification_report.txt"):
        """Generate and save detailed classification report."""
        report = classification_report(y_true, y_pred, target_names=['Fake', 'Real'])
        
        # Save report to file
        report_path = self.figures_dir.parent / save_name
        with open(report_path, 'w') as f:
            f.write("Fake News Detection - Classification Report\n")
            f.write("=" * 50 + "\n")
            f.write(report)
        
        logger.info(f"Classification report saved to {report_path}")
        logger.info(f"Classification Report:\n{report}")
        
        return report
    
    def evaluate_model(self, trainer: BaselineModelTrainer, test_df: pd.DataFrame):
        """Comprehensive model evaluation."""
        logger.info("Starting comprehensive model evaluation...")
        
        # Prepare test features
        if 'label' not in test_df.columns:
            logger.warning("No labels found in test data. Cannot evaluate model.")
            return None
        
        X_test = trainer.feature_extractor.transform(test_df)
        y_test = test_df['label'].values
        
        # Make predictions
        y_pred = trainer.model.predict(X_test)
        y_pred_proba = trainer.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
        self.print_metrics(metrics)
        
        # Generate visualizations
        if self.config['evaluation']['plot_confusion_matrix']:
            self.plot_confusion_matrix(y_test, y_pred)
        
        if self.config['evaluation']['plot_roc_curve']:
            self.plot_roc_curve(y_test, y_pred_proba)
        
        self.plot_precision_recall_curve(y_test, y_pred_proba)
        
        if self.config['evaluation']['plot_feature_importance']:
            self.plot_feature_importance(trainer)
        
        self.plot_prediction_distribution(y_pred_proba, y_test)
        
        # Generate classification report
        self.generate_classification_report(y_test, y_pred)
        
        return metrics, y_pred, y_pred_proba


def main():
    """Main evaluation script."""
    # Load configuration
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format=config['logging']['format']
    )
    
    # Load trained model
    trainer = BaselineModelTrainer(config)
    trainer.load_model()
    
    # Load test data
    logger.info("Loading test data...")
    _, test_df = load_and_preprocess_data(config)
    
    if test_df is None:
        logger.error("No test data available for evaluation")
        return
    
    # Initialize evaluator
    evaluator = ModelEvaluator(config)
    
    # Evaluate model
    results = evaluator.evaluate_model(trainer, test_df)
    
    logger.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
