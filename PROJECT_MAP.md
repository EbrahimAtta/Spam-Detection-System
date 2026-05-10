# PROJECT MAP — Spam Detection System

## TECH_STACK
| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.11+ | Runtime |
| scikit-learn | 1.6+ | ML models, TF-IDF, Pipeline, GridSearchCV |
| nltk | 3.9+ | Tokenization |
| streamlit | 1.40+ | UI deployment |
| pandas | 2.2+ | Data handling |
| numpy | 1.26+ | Numerical ops |
| joblib | 1.4+ | Model serialization |
| matplotlib | 3.9+ | Confusion matrix, keyword plots |
| seaborn | 0.13+ | Heatmap styling |

## SYSTEM_FLOW
```
                        ┌──────────────────────────────┐
                        │      FeatureUnion             │
                        │  ┌──────────────────────┐    │
Raw Text → TextCleaner →│  │ TF-IDF (cleaned text)│    │
                        │  ├──────────────────────┤    │ → hstack → Classifier
                        │  │ FeatureExtractor +   │    │
                        │  │ MinMaxScaler (raw)   │    │
                        │  └──────────────────────┘    │
                        └──────────────────────────────┘
```

## ARCHITECTURE (sklearn Pipeline)
```
spam-detector/
├── preprocess.py      # TextCleaner, FeatureExtractor, build_pipeline()
├── models.py          # Model configs, GridSearchCV (f1_spam scoring)
├── train.py           # Pipeline orchestration, no manual hstack
├── evaluation.py      # Metrics, FN/FP tracking, f1_spam CV
├── logger.py          # CSV-based prediction logger
├── app.py             # Streamlit UI
├── data/              # Dataset (auto-downloaded)
├── artifacts/         # model.pkl, vectorizer.pkl (FeatureUnion), results.json
├── logs/              # predictions.csv
├── requirements.txt
├── PROJECT_MAP.md
├── .gitignore
└── README.md
```

**Preprocessor** (`vectorizer.pkl`): `FeatureUnion([tfidf, extra])` saved as a single artifact.

## DATASET
- **Source**: SMS Spam Collection (UCI ML Repository)
- **Size**: 5,572 messages
- **Classes**: Ham (87%), Spam (13%)
- **Format**: Tab-separated `label\ttext`
- **Download**: Automatic on first `train.py` run

## MODEL STRATEGY
| Model | Role | GridSearchCV Params |
|-------|------|---------------------|
| MultinomialNB | Baseline | `alpha: [0.1, 0.5, 1, 2, 5]` |
| LinearSVC | Primary | `C: [0.01, 0.1, 1, 10]` |
| LogisticRegression | Comparison | `C: [0.1, 1, 10]` |

Selection: **Best F1-score for spam class** (`pos_label=1`).

## FEATURE ENGINEERING
| Feature | Source | Description |
|---------|--------|-------------|
| TF-IDF (1-2 ngrams) | Cleaned text | 10,000 max features, min_df=2, sublinear_tf |
| Text length | Raw text | Character count |
| Exclamation count | Raw text | Number of `!` characters |
| Digit count | Raw text | Number of digit characters |
| Uppercase count | Raw text | Number of uppercase characters |
| URL presence | Raw text | Binary: regex match `http\S+\|www\.\S+` |

All numeric features scaled with `MinMaxScaler` before concatenation.

## EVALUATION PLAN
- **Split**: Stratified 80/20 on raw text
- **Cross-validation**: 5-fold (scoring: f1 for spam class)
- **Hyperparameter tuning**: GridSearchCV
- **Metrics**: Accuracy, Precision, Recall, F1 (weighted + per-class), FN/FP
- **Target**: F1-score for spam > 95%
- **Visualizations**: Confusion matrix (with FN/FP labels), ROC-AUC curve, Top 20 spam keywords

## ARCHITECTURAL CHANGES (Round 2)
| Change | Problem Fixed | Impact |
|--------|---------------|--------|
| `FeatureUnion` + `Pipeline` | Manual hstack (inconsistent train/predict) | Single artifact for all preprocessing |
| `TextCleaner` transformer | Cleaning applied consistently | No train/test mismatch |
| `FeatureExtractor` transformer | Duplicated `build_extra_features` | Single source of truth |
| `MinMaxScaler` on extra features | Feature magnitude mismatch (100x vs TF-IDF) | LinearSVC converges, NB compatible |
| GridSearchCV scoring `f1(pos_label=1)` | Used `f1_weighted` (ignored spam priority) | Model optimized for what matters |
| Model selection `metrics['f1_spam']` | Best model chosen by wrong metric | Spam class explicitly prioritized |
| Cross-validation scorer changed | CV didn't match selection metric | Consistent optimization |
| FN/FP tracked in evaluation | No visibility into real-world cost | Confusion matrix annotated |
| URL regex `re.IGNORECASE` | Case-sensitive URL detection | Catches `HTTP://`, `HtTp://` |
| max_iter=10000 for LinearSVC | ConvergenceWarning during CV | Stable training |

## SYSTEM STATUS (latest run)
| Metric | Value |
|--------|-------|
| Best model | **LinearSVC** (C=1.0) |
| Test F1 (spam class) | **0.9589** |
| Test Recall (spam) | **0.9396** |
| Test F1 (weighted) | 0.9812 |
| False Negatives (spam missed) | 9 |
| Feature matrix shape | (4457, 7176) |

## ORPHANS & PENDING
| Status | Task |
|--------|------|
| DONE | Preprocessing: TextCleaner + FeatureExtractor + MinMaxScaler in FeatureUnion |
| DONE | Model scoring uses f1(pos_label=1) |
| DONE | Model selection uses f1_spam |
| DONE | Cross-validation uses f1_spam |
| DONE | No manual hstack |
| DONE | URL regex case-insensitive |
| DONE | FN/FP tracked in evaluation |
| DONE | app.py uses preprocessor for prediction |
| DONE | requirements.txt, .gitignore, README.md |
