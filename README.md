# AI-Powered SMS & Email Spam Detection System

A modular ML system that classifies messages as **Spam** or **Ham (Not Spam)** with model comparison, confidence scores, and a Streamlit web UI.

| Capability | Detail |
|------------|--------|
| Model comparison | Trains ComplementNB, LinearSVC, LogisticRegression; auto-picks best by F1-spam |
| Confidence scores | Every prediction includes a calibrated probability (0–100%) |
| Consistent preprocessing | Identical `FeatureUnion` pipeline in training and inference — no leakage |
| Web UI | Streamlit app with prediction, analytics dashboard, and data export |
| Evaluation | Confusion matrix, ROC-AUC, Precision-Recall curves, top spam keywords |
| Logging | Timestamped prediction logs to CSV with export/clear |

## Quick Start

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## System Architecture

```
Training Pipeline:
  spam.csv ──► 80/20 split ──► FeatureUnion ──► GridSearchCV (×3 models) ──► Best model ──► model.pkl
                                   │                                              │
                              TfidfVectorizer + FeatureExtractor           CalibratedClassifierCV
                                   │
                              vectorizer.pkl

Prediction Flow:
  User text ──► FeatureUnion (vectorizer.pkl) ──► model.pkl ──► label + confidence
```

## Project Structure

| File | Purpose |
|------|---------|
| `preprocess.py` | `TextCleaner`, `FeatureExtractor`, `build_pipeline()` — `FeatureUnion` of TF-IDF + numeric features |
| `models.py` | Model configs (`ComplementNB`, `LinearSVC`, `LogisticRegression`), `GridSearchCV` with F1-spam scoring |
| `train.py` | End-to-end pipeline: load, split, preprocess, tune, calibrate, evaluate, save artifacts |
| `evaluation.py` | Metrics (accuracy, precision, recall, F1 per-class), confusion matrix, ROC/PR curves, top keywords |
| `logger.py` | CSV-based prediction logging with stats, export, and clear |
| `app.py` | Streamlit UI: prediction page, analytics dashboard, data export |

## ML Pipeline

### Dataset
**SMS Spam Collection** (UCI ML Repository) — 5,572 messages (4,825 ham, 747 spam). Auto-downloaded on first `train.py` run.

### Preprocessing

| Step | Input | Output |
|------|-------|--------|
| Clean | `"FREE Entry!!"` | `"free entry"` (URLs→URL, digits→NUMBER, `!?` kept, stopwords removed, Porter stemmed) |
| TF-IDF | Cleaned text | Sparse vector (max 10K features, 1-2 ngrams, min_df=2, sublinear_tf) |
| Extra features | Raw text | 5 numeric features: length, `!` count, digit count, uppercase count, URL presence |
| Union | Both branches | `FeatureUnion([tfidf, extra])` with `MinMaxScaler` on numeric features |

### Models

| Model | Params tuned | Selection |
|-------|-------------|-----------|
| `ComplementNB` | alpha ∈ {0.1, 0.5, 1, 2, 5} | CV F1-spam |
| `LinearSVC` | C ∈ {0.01, 0.1, 1, 10} | CV F1-spam |
| `LogisticRegression` (saga) | C ∈ {0.01, 0.1, 1, 10}, penalty ∈ {l1, l2} | CV F1-spam |

Best model is wrapped in `CalibratedClassifierCV(method='sigmoid')` for proper probability outputs.

### Evaluation

- **Split**: Stratified 80/20
- **Cross-validation**: 5-fold, scoring = F1 for spam class
- **Metrics**: Accuracy, Precision, Recall, F1 (weighted + per-class), FN/FP
- **Selection**: Best model chosen by **CV F1-spam mean** (test set is for final evaluation only)

## Sample Performance

| Metric | Value |
|--------|-------|
| Best model | LinearSVC (C=1.0) |
| Test F1 (spam) | 0.9589 |
| Test Recall (spam) | 0.9396 |
| False Negatives (spam missed) | 9 |

## Configuration

| Setting | File | Default | Description |
|---------|------|---------|-------------|
| TF-IDF max features | `preprocess.py:97` | 10,000 | Vocabulary size |
| N-gram range | `preprocess.py:97` | (1, 2) | N-gram order |
| GridSearchCV folds | `models.py:31` | 5 | CV folds |
| Test split | `train.py:28` | 0.2 | Hold-out ratio |
| Random state | `train.py:30` | 42 | Reproducibility |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `model.pkl` not found | Run `python train.py` first |
| NLTK download error | Run `python -c "import nltk; nltk.download('punkt')"` |
| Module not found | Run from project root (`cd` to directory) |
| Port in use | `streamlit run app.py --server.port 8502` |

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| Language | Python | 3.11+ |
| ML | scikit-learn | 1.6+ |
| NLP | NLTK | 3.9+ |
| Data | pandas, numpy | 2.2+, 1.26+ |
| UI | Streamlit | 1.40+ |
| Serialization | joblib | 1.4+ |
| Visualization | matplotlib, seaborn | 3.9+, 0.13+ |

## Dataset Credit

SMS Spam Collection Dataset — UCI Machine Learning Repository.
Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* 2011.
