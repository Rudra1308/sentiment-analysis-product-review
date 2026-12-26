# Sentiment Analysis for Product Reviews

End-to-end E-commerce NLP project that classifies customer product reviews into **positive**, **neutral**, and **negative** sentiments using TF-IDF features and Scikit-learn classifiers, complete with evaluation visualizations, misclassification analysis, a documented Jupyter notebook, and an interactive Streamlit dashboard.

## Project Structure

```text
.
├── app.py                              # Interactive Streamlit dashboard
├── main.py                             # End-to-end training & evaluation CLI
├── requirements.txt                    # Python dependencies
├── pyproject.toml                      # Pytest configuration
├── src/
│   ├── config.py                       # Centralized paths & constants
│   ├── data_loader.py                  # Kaggle CSV loader + sample dataset generator
│   ├── preprocess.py                   # Cleaning, tokenization, stopwords, lemmatization
│   ├── features.py                     # TF-IDF vectorization & persistence
│   ├── train.py                        # Model comparison (NB, LogReg, Linear SVM)
│   └── evaluate.py                     # Accuracy/F1 metrics, charts & error analysis
├── tests/                              # Automated unit tests per module
├── notebooks/
│   └── sentiment_analysis_walkthrough.ipynb
├── data/                               # Sample & processed review datasets (generated)
├── models/                             # Saved model, vectorizer & metadata (generated)
└── reports/                            # Metrics JSON, charts & misclassified CSV (generated)
```

## Quick Start

1. **Activate the virtual environment** (Windows PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Train & evaluate** on the built-in sample dataset:
   ```powershell
   python main.py
   ```
   Or plug in a real **Kaggle Amazon Product Reviews CSV**:
   ```powershell
   python main.py --data path\to\Reviews.csv
   ```
   The loader automatically detects common Kaggle schemas (`Text`/`Score`, `reviewText`/`overall`, `reviews.text`/`reviews.rating`, or `text`/`rating`).
3. **Run the automated test suite**:
   ```powershell
   pytest -v
   ```
4. **Launch the interactive Streamlit dashboard**:
   ```powershell
   streamlit run app.py
   ```
5. **Explore the Jupyter walkthrough**:
   ```powershell
   jupyter notebook notebooks/sentiment_analysis_walkthrough.ipynb
   ```

## Methodology

- **Preprocessing**: Lowercasing, HTML/URL stripping, contraction expansion, negation-aware stopword removal (keeping words like `not`, `no`, `never`, `but`), tokenization, and WordNet lemmatization (with automatic offline fallback).
- **Features**: TF-IDF with unigrams + bigrams `(1, 2)` and sublinear TF scaling, fit strictly on the training split to prevent data leakage.
- **Models Compared**: Multinomial Naive Bayes, Logistic Regression (`class_weight="balanced"`), and Calibrated Linear SVM (`class_weight="balanced"`).
- **Evaluation**: 5-fold stratified cross-validation (`f1_macro`), held-out test Accuracy, Macro F1, Weighted F1, confusion matrix heatmap, and misclassified review export.
