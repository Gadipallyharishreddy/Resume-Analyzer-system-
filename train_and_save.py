"""
train_and_save.py

Train an improved TF-IDF + GridSearchCV pipeline on resume_data.csv and save artifacts.
Uses regex cleaning and grid search for hyperparameter tuning.

Usage (PowerShell):
    python train_and_save.py

Outputs:
 - models/vectorizer.pkl  # TF-IDF vectorizer
 - models/model.pkl       # Best model from CV
 - models/metrics.json    # Training metrics and best params
"""

import json
import re
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

DATA_PATH = Path(__file__).parent / "data" / "resume_data.csv"
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

def preprocess_text(text):
    """Clean text using regex patterns."""
    # Convert to string and basic cleaning
    text = str(text).lower()
    
    # Remove emails and URLs
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+|www.\S+', ' ', text)
    
    # Remove special chars and extra whitespace
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Remove very short words (len < 3)
    words = [w for w in text.split() if len(w) > 2]
    return ' '.join(words)


def load_and_preprocess(path=DATA_PATH):
    print("Loading and preprocessing data...")
    df = pd.read_csv(path, encoding='latin-1')
    if 'resume_text' not in df.columns or 'class' not in df.columns:
        cols = df.columns.tolist()
        raise RuntimeError(f"Expected columns 'resume_text' and 'class' in {path}; found: {cols}")

    df = df[['resume_text', 'class']].copy()
    print("Cleaning text...")
    df['resume_text'] = df['resume_text'].apply(preprocess_text)
    df['label'] = df['class'].apply(lambda x: 1 if str(x).strip().lower() == 'flagged' else 0)
    return df


def train_and_save():
    print(f"Loading data from {DATA_PATH}")
    df = load_and_preprocess()
    X = df['resume_text'].values
    y = df['label'].values

    # Split with stratification (dataset is imbalanced)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create a pipeline with TF-IDF and classifier options
    pipeline = Pipeline([
        ('vectorizer', TfidfVectorizer(
            min_df=2, max_df=0.95,
            ngram_range=(1, 2),  # unigrams and bigrams
            use_idf=True,
            smooth_idf=True
        )),
        ('classifier', MultinomialNB())  # will try SVM too via param_grid
    ])

    # Grid search parameters
    param_grid = [
        # NB params
        {
            'vectorizer__max_features': [5000, 10000],
            'classifier': [MultinomialNB()],
            'classifier__alpha': [0.1, 1.0]
        },
        # LinearSVC params
        {
            'vectorizer__max_features': [5000, 10000],
            'classifier': [LinearSVC(random_state=42)],
            'classifier__C': [0.1, 1.0]
        }
    ]

    # Run grid search with cross-validation
    print("Running grid search with 5-fold CV...")
    grid_search = GridSearchCV(
        pipeline, param_grid,
        cv=5, n_jobs=-1,
        scoring='f1',  # optimize for F1 (balanced accuracy)
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    # Get best model and evaluate
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # Compute metrics
    cls_report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()

    # Save artifacts and metrics
    print("\nSaving artifacts...")
    vect_path = MODELS_DIR / 'vectorizer.pkl'
    model_path = MODELS_DIR / 'model.pkl'
    metrics_path = MODELS_DIR / 'metrics.json'

    # Get vectorizer and model from pipeline
    joblib.dump(best_model.named_steps['vectorizer'], vect_path)
    joblib.dump(best_model.named_steps['classifier'], model_path)

    # Save metrics and best params (with serializable values)
    best_params = {}
    for k, v in grid_search.best_params_.items():
        if k == 'classifier':
            best_params[k] = v.__class__.__name__
        else:
            best_params[k] = v

    metrics = {
        'best_params': best_params,
        'best_score': float(grid_search.best_score_),
        'classification_report': cls_report,
        'confusion_matrix': conf_matrix
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.3f}")
    print("\nClassification report (test):")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"\nSaved artifacts to {MODELS_DIR}/")


if __name__ == '__main__':
    train_and_save()
