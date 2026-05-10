import os
import joblib
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, f1_score

ARTIFACTS_DIR = 'artifacts'
MODEL_PATH = os.path.join(ARTIFACTS_DIR, 'model.pkl')
VECTORIZER_PATH = os.path.join(ARTIFACTS_DIR, 'vectorizer.pkl')

SCORER = make_scorer(f1_score, pos_label=1)

MODEL_CONFIGS = {
    'complement_nb': {
        'model': ComplementNB(),
        'params': {'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]},
    },
    'linear_svc': {
        'model': LinearSVC(max_iter=10000, dual='auto', random_state=42, class_weight='balanced'),
        'params': {'C': [0.01, 0.1, 1.0, 10.0]},
    },
    'logistic_regression': {
        'model': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, solver='saga'),
        'params': {'C': [0.01, 0.1, 1.0, 10.0], 'l1_ratio': [0, 1]},
    },
}


def train_model(name, X_train, y_train, cv=5):
    config = MODEL_CONFIGS.get(name)
    if config is None:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_CONFIGS.keys())}")
    gs = GridSearchCV(
        config['model'], config['params'],
        cv=cv, scoring=SCORER, n_jobs=-1, verbose=0
    )
    gs.fit(X_train, y_train)
    return gs


def save_artifact(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_artifact(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No artifact found at {path}. Run train.py first.")
    return joblib.load(path)


def save_model(model, path=MODEL_PATH):
    save_artifact(model, path)


def load_model(path=MODEL_PATH):
    return load_artifact(path)


def save_vectorizer(vectorizer, path=VECTORIZER_PATH):
    save_artifact(vectorizer, path)


def load_vectorizer(path=VECTORIZER_PATH):
    return load_artifact(path)


def save_all_models(models, directory=ARTIFACTS_DIR):
    os.makedirs(directory, exist_ok=True)
    for name, estimator in models.items():
        save_artifact(estimator, os.path.join(directory, f'{name}_model.pkl'))


def load_model_by_name(name, directory=ARTIFACTS_DIR):
    path = os.path.join(directory, f'{name}_model.pkl')
    return load_artifact(path) if os.path.exists(path) else None
