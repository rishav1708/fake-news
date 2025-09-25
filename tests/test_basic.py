"""
Basic tests for the fake news detection project.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add the src directory to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import load_config, validate_config
from src.data.load_data import DataLoader
from src.features.text_features import TextFeatureExtractor


class TestConfig:
    """Test configuration utilities."""
    
    def test_load_config(self):
        """Test loading configuration file."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        assert isinstance(config, dict)
        assert 'data' in config
        assert 'models' in config
        assert 'preprocessing' in config
    
    def test_validate_config(self):
        """Test configuration validation."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        # Should not raise an exception
        result = validate_config(config)
        assert result is True


class TestDataLoader:
    """Test data loading functionality."""
    
    def test_data_loader_init(self):
        """Test DataLoader initialization."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        loader = DataLoader(config)
        assert loader.config == config
        assert hasattr(loader, 'stop_words')
        assert hasattr(loader, 'stemmer')
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        loader = DataLoader(config)
        
        # Test basic cleaning
        dirty_text = "This is a TEST with URLs http://example.com and email@test.com!!!"
        clean_text = loader.clean_text(dirty_text)
        
        assert isinstance(clean_text, str)
        assert len(clean_text) > 0
        assert "http://example.com" not in clean_text
        assert "@" not in clean_text
    
    def test_clean_text_empty(self):
        """Test cleaning empty or None text."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        loader = DataLoader(config)
        
        assert loader.clean_text("") == ""
        assert loader.clean_text(None) == ""
        assert loader.clean_text(pd.NA) == ""
    
    def test_create_features(self):
        """Test feature creation from DataFrame."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        loader = DataLoader(config)
        
        # Create sample DataFrame
        sample_df = pd.DataFrame({
            'id': [1, 2, 3],
            'title': ['Test Title 1', 'Test Title 2', 'Test Title 3'],
            'author': ['Author 1', 'Author 2', 'Author 3'],
            'text': ['This is test text 1', 'This is test text 2', 'This is test text 3'],
            'label': [0, 1, 0]
        })
        
        processed_df = loader.create_features(sample_df)
        
        assert isinstance(processed_df, pd.DataFrame)
        assert len(processed_df) <= len(sample_df)  # May filter short texts
        assert 'clean_title' in processed_df.columns
        assert 'clean_text' in processed_df.columns
        assert 'combined_text' in processed_df.columns


class TestTextFeatureExtractor:
    """Test text feature extraction functionality."""
    
    def test_feature_extractor_init(self):
        """Test TextFeatureExtractor initialization."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        extractor = TextFeatureExtractor(config)
        assert extractor.config == config
        assert extractor.vectorizer is not None
    
    def test_fit_transform(self):
        """Test fitting and transforming text data."""
        config_path = project_root / "configs" / "config.yaml"
        config = load_config(str(config_path))
        
        extractor = TextFeatureExtractor(config)
        
        # Create sample data
        sample_texts = [
            "This is a sample news article about politics",
            "Another article about sports and games",
            "Technology news about artificial intelligence",
            "Weather report for today and tomorrow"
        ]
        
        sample_df = pd.DataFrame({
            'combined_text': sample_texts
        })
        
        # Fit and transform
        features = extractor.fit_transform(sample_df)
        
        assert features.shape[0] == len(sample_texts)
        assert features.shape[1] > 0
        assert hasattr(features, 'toarray')  # Should be scipy sparse matrix


class TestProjectStructure:
    """Test project structure and file organization."""
    
    def test_required_directories_exist(self):
        """Test that required directories exist."""
        required_dirs = [
            "src",
            "configs", 
            "scripts",
            "data",
            "models",
            "notebooks",
            "reports",
            "tests"
        ]
        
        for dir_name in required_dirs:
            dir_path = project_root / dir_name
            assert dir_path.exists(), f"Required directory missing: {dir_name}"
            assert dir_path.is_dir(), f"Path is not a directory: {dir_name}"
    
    def test_required_files_exist(self):
        """Test that required files exist."""
        required_files = [
            "README.md",
            "requirements.txt", 
            "requirements-transformers.txt",
            "configs/config.yaml",
            ".gitignore",
            "LICENSE"
        ]
        
        for file_name in required_files:
            file_path = project_root / file_name
            assert file_path.exists(), f"Required file missing: {file_name}"
            assert file_path.is_file(), f"Path is not a file: {file_name}"
    
    def test_python_modules_importable(self):
        """Test that main Python modules can be imported."""
        try:
            from src.data import load_data
            from src.features import text_features
            from src.models import train_baseline, predict, evaluate
            from src.utils import config
        except ImportError as e:
            pytest.fail(f"Failed to import modules: {e}")


if __name__ == "__main__":
    # Run tests if script is executed directly
    pytest.main([__file__, "-v"])
