import re
import os
import urllib.request
import zipfile
import nltk
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import MinMaxScaler

nltk.download('punkt', quiet=True)

DATA_DIR = 'data'
DATA_FILE = os.path.join(DATA_DIR, 'spam.csv')
DATA_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'


def clean_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+', ' URL ', text, flags=re.IGNORECASE)
    text = re.sub(r'\d+', ' NUMBER ', text)
    text = re.sub(r'[^\w\s!?]', '', text)
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if len(t) > 1]
    return ' '.join(tokens)


def download_data(force=False):
    if os.path.exists(DATA_FILE) and not force:
        return DATA_FILE
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, 'smsspamcollection.zip')
    print(f"Downloading dataset from {DATA_URL}...")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(DATA_DIR)
    src = os.path.join(DATA_DIR, 'SMSSpamCollection')
    df = pd.read_csv(src, sep='\t', header=None, names=['label', 'text'], encoding='utf-8')
    df.to_csv(DATA_FILE, index=False)
    os.remove(zip_path)
    os.remove(src)
    print(f"Dataset saved to {DATA_FILE}")
    return DATA_FILE


def load_data(path=DATA_FILE):
    if not os.path.exists(path):
        download_data()
    df = pd.read_csv(path, encoding='latin-1')
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})
    elif 'label' not in df.columns or 'text' not in df.columns:
        with open(path, 'r', encoding='latin-1') as f:
            first = f.readline().strip()
        if '\t' in first and ('ham' in first.lower() or 'spam' in first.lower()):
            df = pd.read_csv(path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
        else:
            raise ValueError("Dataset must contain 'label' and 'text' columns (or tab-separated label\\ttext format)")
    df['label'] = df['label'].str.lower().str.strip().map({'ham': 0, 'spam': 1})
    df = df.dropna().reset_index(drop=True)
    if df['label'].isna().any():
        invalid = df[df['label'].isna()]['label'].unique()
        raise ValueError(f"Invalid labels found: {invalid}. Expected 'ham' or 'spam'.")
    return df


class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_text(t) for t in X]


class FeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._row(t) for t in X])

    @staticmethod
    def _row(text):
        text = str(text)
        return [
            len(text),
            text.count('!'),
            sum(c.isdigit() for c in text),
            sum(c.isupper() for c in text),
            1 if re.search(r'http\S+|www\.\S+', text, re.IGNORECASE) else 0,
        ]


def build_pipeline(max_features=10000, ngram_range=(1, 2)):
    return FeatureUnion([
        ('tfidf', Pipeline([
            ('clean', TextCleaner()),
            ('vectorizer', TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words='english',
                min_df=2,
                sublinear_tf=True,
            )),
        ])),
        ('extra', Pipeline([
            ('extract', FeatureExtractor()),
            ('scale', MinMaxScaler()),
        ])),
    ])
