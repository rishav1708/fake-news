"""
Transformer-based model training module for fake news detection.
Requires additional dependencies: transformers, torch, datasets

Install with: pip install -r requirements-transformers.txt
"""

import pandas as pd
import numpy as np
import yaml
import logging
from pathlib import Path
import warnings

try:
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        TrainingArguments, Trainer, DataCollatorWithPadding
    )
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    warnings.warn(
        "Transformers dependencies not available. "
        "Install with: pip install -r requirements-transformers.txt"
    )

from src.data.load_data import load_and_preprocess_data

logger = logging.getLogger(__name__)


class TransformerModelTrainer:
    """Trainer for transformer-based fake news detection models."""
    
    def __init__(self, config: dict):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Transformers dependencies not available. "
                "Install with: pip install -r requirements-transformers.txt"
            )
        
        self.config = config
        self.tokenizer = None
        self.model = None
        self.trainer = None
    
    def setup_model_and_tokenizer(self):
        """Initialize model and tokenizer."""
        model_name = self.config['transformer']['model_name']
        
        logger.info(f"Loading model and tokenizer: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=2
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def prepare_datasets(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """Prepare datasets for training."""
        def tokenize_function(examples):
            # Use combined text if available, otherwise use text column
            texts = examples.get('combined_text', examples.get('text', examples['clean_text']))
            
            return self.tokenizer(
                texts,
                truncation=True,
                padding=False,
                max_length=self.config['transformer']['max_length']
            )
        
        # Prepare training dataset
        train_texts = []
        train_labels = []
        
        text_col = 'combined_text' if 'combined_text' in train_df.columns else 'clean_text'
        
        for _, row in train_df.iterrows():
            train_texts.append(row[text_col])
            train_labels.append(int(row['label']))
        
        train_dataset = Dataset.from_dict({
            'text': train_texts,
            'labels': train_labels
        })
        
        train_dataset = train_dataset.map(tokenize_function, batched=True)
        
        # Prepare validation dataset if provided
        val_dataset = None
        if val_df is not None:
            val_texts = []
            val_labels = []
            
            for _, row in val_df.iterrows():
                val_texts.append(row[text_col])
                val_labels.append(int(row['label']))
            
            val_dataset = Dataset.from_dict({
                'text': val_texts,
                'labels': val_labels
            })
            
            val_dataset = val_dataset.map(tokenize_function, batched=True)
        
        return train_dataset, val_dataset
    
    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation."""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, average='binary'
        )
        accuracy = accuracy_score(labels, predictions)
        
        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        """Train the transformer model."""
        # Setup model and tokenizer
        self.setup_model_and_tokenizer()
        
        # Prepare datasets
        train_dataset, val_dataset = self.prepare_datasets(train_df, val_df)
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir='./results',
            num_train_epochs=self.config['transformer']['num_epochs'],
            per_device_train_batch_size=self.config['transformer']['batch_size'],
            per_device_eval_batch_size=self.config['transformer']['batch_size'],
            warmup_steps=self.config['transformer']['warmup_steps'],
            weight_decay=self.config['transformer']['weight_decay'],
            logging_dir='./logs',
            logging_steps=100,
            evaluation_strategy="steps" if val_dataset else "no",
            eval_steps=500 if val_dataset else None,
            save_strategy="steps",
            save_steps=1000,
            load_best_model_at_end=True if val_dataset else False,
            metric_for_best_model="f1" if val_dataset else None,
            learning_rate=self.config['transformer']['learning_rate'],
        )
        
        # Setup data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # Train the model
        logger.info("Starting transformer model training...")
        self.trainer.train()
        
        logger.info("Training completed!")
        
        return self.trainer
    
    def evaluate(self, test_df: pd.DataFrame):
        """Evaluate the trained model."""
        if self.trainer is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare test dataset
        _, test_dataset = self.prepare_datasets(test_df, test_df)
        
        # Evaluate
        results = self.trainer.evaluate(test_dataset)
        
        logger.info("Evaluation Results:")
        for metric, value in results.items():
            logger.info(f"{metric}: {value:.4f}")
        
        return results
    
    def save_model(self, output_dir: str = None):
        """Save the trained model."""
        if self.trainer is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if output_dir is None:
            models_dir = Path(self.config['models']['output_dir'])
            output_dir = models_dir / self.config['models']['transformer_model']
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        self.trainer.save_model(str(output_dir))
        self.tokenizer.save_pretrained(str(output_dir))
        
        logger.info(f"Transformer model saved to {output_dir}")
        
        return output_dir
    
    def predict(self, texts, batch_size: int = 8):
        """Make predictions on new texts."""
        if self.trainer is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Tokenize texts
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config['transformer']['max_length'],
            return_tensors='pt'
        )
        
        # Make predictions
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**encodings)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        return predictions.cpu().numpy()


def main():
    """Main transformer training script."""
    if not TRANSFORMERS_AVAILABLE:
        print("Error: Transformers dependencies not available.")
        print("Install with: pip install -r requirements-transformers.txt")
        return
    
    # Load configuration
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format=config['logging']['format']
    )
    
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    if device.type == 'cpu':
        logger.warning(
            "Training on CPU will be very slow. "
            "Consider using a GPU for transformer training."
        )
    
    # Load and preprocess data
    logger.info("Loading and preprocessing data...")
    train_df, test_df = load_and_preprocess_data(config)
    
    # Split training data for validation
    from sklearn.model_selection import train_test_split
    
    train_split, val_split = train_test_split(
        train_df, 
        test_size=0.2, 
        random_state=42, 
        stratify=train_df['label']
    )
    
    # Initialize trainer
    trainer = TransformerModelTrainer(config)
    
    # Train model
    trainer.train(train_split, val_split)
    
    # Evaluate on validation set
    if len(val_split) > 0:
        trainer.evaluate(val_split)
    
    # Save model
    trainer.save_model()
    
    logger.info("Transformer training completed successfully!")


if __name__ == "__main__":
    main()
