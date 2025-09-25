"""
Configuration utilities for the fake news detection project.
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, config['logging']['level']),
        format=config['logging']['format']
    )


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration parameters."""
    required_sections = ['data', 'models', 'preprocessing', 'tfidf', 'baseline', 'training']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    
    # Validate data paths
    data_config = config['data']
    required_data_keys = ['raw_dir', 'processed_dir', 'train_file', 'test_file']
    
    for key in required_data_keys:
        if key not in data_config:
            raise ValueError(f"Missing required data config key: {key}")
    
    # Validate TF-IDF parameters
    tfidf_config = config['tfidf']
    if tfidf_config['max_features'] <= 0:
        raise ValueError("max_features must be positive")
    
    if not (0 < tfidf_config['min_df'] < 1 or tfidf_config['min_df'] >= 1):
        raise ValueError("min_df must be positive")
    
    if not (0 < tfidf_config['max_df'] <= 1):
        raise ValueError("max_df must be between 0 and 1")
    
    # Validate ngram range
    ngram_range = tfidf_config['ngram_range']
    if len(ngram_range) != 2 or ngram_range[0] > ngram_range[1]:
        raise ValueError("Invalid ngram_range")
    
    return True


def create_directories(config: Dict[str, Any]) -> None:
    """Create necessary directories based on configuration."""
    directories = [
        config['data']['raw_dir'],
        config['data']['processed_dir'],
        config['models']['output_dir'],
        config['reports']['output_dir'],
        config['reports']['figures_dir']
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Test configuration loading and validation
    try:
        config = load_config()
        validate_config(config)
        print("Configuration loaded and validated successfully!")
    except Exception as e:
        print(f"Configuration error: {e}")
