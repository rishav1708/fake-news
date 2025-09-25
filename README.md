# Fake News Detection

A machine learning project to classify news articles as real or fake using text classification techniques. Implements both traditional ML approaches (TF-IDF + Logistic Regression) and modern Transformer-based methods.

## 🎯 Project Overview

This project provides:
- **Traditional ML Pipeline**: TF-IDF vectorization with Logistic Regression
- **Modern ML Pipeline**: Pre-trained Transformer models (BERT, RoBERTa)
- **Complete MLOps**: Data preprocessing, model training, evaluation, and deployment scripts
- **Windows-Ready**: PowerShell scripts for easy setup and execution on Windows

## 📊 Dataset

The project uses the [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news) which contains:
- Training set: ~20,000 news articles
- Test set: ~5,000 news articles
- Features: `id`, `title`, `author`, `text`
- Target: `label` (0 = fake, 1 = real)

## 🛠️ Setup

### Prerequisites
- Python 3.8+ 
- Kaggle account and API credentials
- Git (optional)

### Quick Start

1. **Clone/Download this project**
```powershell
# If using git:
git clone <your-repo-url>
cd fake-news-detector

# Or download and extract the project folder
```

2. **Set up environment**
```powershell
.\scripts\setup_env.ps1
```

3. **Configure Kaggle API**
   - Install Kaggle API: `pip install kaggle`
   - Place your `kaggle.json` in `%USERPROFILE%\.kaggle\`
   - Or set environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY`

4. **Download dataset**
```powershell
.\scripts\download_data.ps1
```

5. **Train baseline model**
```powershell
.\scripts\train_baseline.ps1
```

6. **Evaluate model**
```powershell
.\scripts\evaluate_model.ps1
```

## 🏗️ Project Structure

```
fake-news-detector/
├── configs/                 # Configuration files
│   └── config.yaml         
├── data/                   # Data directory
│   ├── raw/               # Raw downloaded data
│   └── processed/         # Processed/cleaned data
├── models/                # Trained model artifacts
├── notebooks/            # Jupyter notebooks for exploration
├── reports/              # Generated analysis reports
│   └── figures/         # Plots and visualizations
├── scripts/             # PowerShell automation scripts
├── src/                # Source code
│   ├── data/          # Data processing modules
│   ├── features/      # Feature engineering
│   ├── models/        # Model definitions and training
│   └── utils/         # Utility functions
├── tests/             # Unit tests
├── requirements.txt   # Python dependencies
└── requirements-transformers.txt  # Additional deps for transformers
```

## 🚀 Usage

### Training Models

**Baseline TF-IDF + Logistic Regression:**
```powershell
python -m src.models.train_baseline
```

**Transformer Model (Optional):**
```powershell
# Install additional dependencies first
pip install -r requirements-transformers.txt
python -m src.models.train_transformer
```

### Making Predictions

```python
from src.models.predict import predict_article

# Load trained model and make prediction
result = predict_article("This is a news article text...", model_path="models/baseline_model.pkl")
print(f"Prediction: {'Fake' if result < 0.5 else 'Real'} (confidence: {result:.3f})")
```

### Jupyter Notebooks

Explore the project interactively:
```powershell
jupyter notebook notebooks/01_data_exploration.ipynb
```

## 📈 Model Performance

### Baseline Model (TF-IDF + Logistic Regression)
- **Accuracy**: ~92-95%
- **Precision**: ~90-93%
- **Recall**: ~90-94%
- **F1-Score**: ~91-93%

### Transformer Model (Optional)
- **Accuracy**: ~96-98%
- **Training Time**: Significantly longer
- **Requirements**: GPU recommended

## 🧪 Testing

Run unit tests:
```powershell
python -m pytest tests/ -v
```

## 🔧 Configuration

Modify `configs/config.yaml` to customize:
- Data paths
- Model parameters
- Training hyperparameters
- Feature engineering options

## 📝 Scripts Reference

- `setup_env.ps1`: Create virtual environment and install dependencies
- `download_data.ps1`: Download Kaggle dataset
- `train_baseline.ps1`: Train TF-IDF baseline model
- `train_transformer.ps1`: Train Transformer model (optional)
- `evaluate_model.ps1`: Generate evaluation reports
- `predict.ps1`: Make predictions on new text

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news)
- Scikit-learn community
- Hugging Face Transformers library

## 📬 Contact

Feel free to reach out for questions or collaboration opportunities!

---

**Note**: This project is for educational purposes. Always verify news from multiple reliable sources.
