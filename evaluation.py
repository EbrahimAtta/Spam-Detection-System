import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    make_scorer
)
from sklearn.model_selection import cross_val_score

F1_SPAM_SCORER = make_scorer(f1_score, pos_label=1)


def evaluate_all(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fn = int(cm[1][0]) if cm.shape == (2, 2) else 0
    fp = int(cm[0][1]) if cm.shape == (2, 2) else 0
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_spam': f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        'f1_ham': f1_score(y_test, y_pred, pos_label=0, zero_division=0),
        'precision_spam': precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        'precision_ham': precision_score(y_test, y_pred, pos_label=0, zero_division=0),
        'recall_spam': recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        'recall_ham': recall_score(y_test, y_pred, pos_label=0, zero_division=0),
        'false_negatives': fn,
        'false_positives': fp,
    }


def cross_validate(model, X, y, cv=5):
    scores = cross_val_score(model, X, y, cv=cv, scoring=F1_SPAM_SCORER)
    return {
        'f1_mean': float(scores.mean()),
        'f1_std': float(scores.std()),
        'f1_scores': scores.tolist(),
    }


def plot_confusion_matrix(model, X_test, y_test, save_path=None):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix\nFN={cm[1][0]} (spam missed) | FP={cm[0][1]} (false alarm)')
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_roc_curve(model, X_test, y_test, save_path=None):
    if hasattr(model, 'predict_proba'):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_score = model.decision_function(X_test)
    else:
        return None
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC-AUC Curve')
    ax.legend(loc='lower right')
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_precision_recall_curve(model, X_test, y_test, save_path=None):
    try:
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_score = model.decision_function(X_test)
        else:
            return None
    except (AttributeError, NotImplementedError):
        return None

    precision, recall, _ = precision_recall_curve(y_test, y_score)
    ap = average_precision_score(y_test, y_score)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color='darkgreen', lw=2,
            label=f'PR (AP = {ap:.4f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_title('Precision-Recall Curve')
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def plot_top_keywords(preprocessor, model, save_path=None, n=20):
    try:
        tfidf_pipe = preprocessor.named_transformers_['tfidf']
        vectorizer = tfidf_pipe.named_steps['vectorizer']
    except (AttributeError, KeyError):
        return None

    feature_names = vectorizer.get_feature_names_out()

    if hasattr(model, 'coef_') and model.coef_ is not None:
        coefs = model.coef_.flatten()
        top_idx = np.argsort(coefs)[-n:]
        scores = coefs[top_idx]
    else:
        return None

    words = [feature_names[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Reds(np.linspace(0.3, 0.9, n))
    ax.barh(range(n), scores, color=colors[::-1])
    ax.set_yticks(range(n))
    ax.set_yticklabels(words)
    ax.set_xlabel('Spam Indicator Score')
    ax.set_title('Top Spam Keywords')
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig
