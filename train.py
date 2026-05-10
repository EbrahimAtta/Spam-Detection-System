import os
import json
import sys
import numpy as np
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from preprocess import load_data, build_pipeline
from models import MODEL_CONFIGS, train_model, save_model, save_vectorizer, save_all_models
from evaluation import evaluate_all, cross_validate, plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve, plot_top_keywords

ARTIFACTS_DIR = 'artifacts'
RESULTS_FILE = os.path.join(ARTIFACTS_DIR, 'results.json')


def run(data_path=None):
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    print("=" * 60)
    print("SPAM DETECTION — TRAINING PIPELINE")
    print("=" * 60)

    print("\n[1/6] Loading data...")
    df = load_data(data_path) if data_path else load_data()
    print(f"      {len(df)} messages loaded")
    print(f"      Class distribution: {df['label'].value_counts().to_dict()}")

    print("\n[2/6] Splitting raw text (stratified 80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'].to_numpy(), df['label'].to_numpy(), test_size=0.2,
        stratify=df['label'], random_state=42
    )
    print(f"      Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[3/6] Building sklearn preprocessor (TF-IDF + extra features)...")
    preprocessor = build_pipeline()
    print(f"      FeatureUnion with TF-IDF (cleaned + vectorized) + FeatureExtractor (5 numeric cols)")

    print("\n[4/6] Fitting preprocessor on training data...")
    X_train_feat = preprocessor.fit_transform(X_train)
    X_test_feat = preprocessor.transform(X_test)
    print(f"      Feature matrix shape: {X_train_feat.shape}")

    print("\n[5/6] Training & tuning models (scoring: f1 for spam class)...")
    results = {}
    all_models = {}
    best_model = None
    best_score = 0.0
    best_name = None

    for name in MODEL_CONFIGS:
        print(f"\n   --- {name} ---")
        try:
            gs = train_model(name, X_train_feat, y_train, cv=5)
            best_est = gs.best_estimator_
            all_models[name] = best_est

            cv_scores = cross_validate(best_est, X_train_feat, y_train, cv=5)
            metrics = evaluate_all(best_est, X_test_feat, y_test)

            results[name] = {
                'best_params': gs.best_params_,
                'cv_f1_spam_mean': cv_scores['f1_mean'],
                'cv_f1_spam_std': cv_scores['f1_std'],
                'test_accuracy': metrics['accuracy'],
                'test_precision': metrics['precision'],
                'test_recall': metrics['recall'],
                'test_f1_weighted': metrics['f1_weighted'],
                'test_f1_spam': metrics['f1_spam'],
                'test_f1_ham': metrics['f1_ham'],
                'precision_spam': metrics['precision_spam'],
                'precision_ham': metrics['precision_ham'],
                'recall_spam': metrics['recall_spam'],
                'recall_ham': metrics['recall_ham'],
            }

            print(f"      Best params: {gs.best_params_}")
            print(f"      CV F1 (spam): {cv_scores['f1_mean']:.4f} (+/- {cv_scores['f1_std']:.4f})")
            print(f"      Test F1 (spam): {metrics['f1_spam']:.4f}")
            print(f"      Test Recall (spam): {metrics['recall_spam']:.4f}")
            print(f"      FN (spam missed): {metrics.get('false_negatives', 'N/A')}")

            # SELECTION: use CV mean ONLY — test set is for final evaluation
            if cv_scores['f1_mean'] > best_score:
                best_score = cv_scores['f1_mean']
                best_model_raw = best_est
                best_name = name
                # Calibrate LinearSVC for proper probability outputs
                if name == 'linear_svc':
                    best_model = CalibratedClassifierCV(
                        best_est, method='sigmoid', cv=3, ensemble=False
                    )
                    best_model.fit(X_train_feat, y_train)
                else:
                    best_model = best_est
                save_model(best_model)
                save_vectorizer(preprocessor)

        except Exception as e:
            print(f"      FAILED: {e}")
            import traceback
            traceback.print_exc()
            results[name] = {'error': str(e)}

    save_all_models(all_models)

    print("\n[6/6] Generating evaluation artifacts...")
    if best_model is not None:
        # Save test data for dynamic plotting in Streamlit app
        if sparse.issparse(X_test_feat):
            sparse.save_npz(os.path.join(ARTIFACTS_DIR, 'X_test.npz'), X_test_feat)
        else:
            np.save(os.path.join(ARTIFACTS_DIR, 'X_test.npy'), X_test_feat)
        np.save(os.path.join(ARTIFACTS_DIR, 'y_test.npy'), y_test)

        plot_confusion_matrix(best_model, X_test_feat, y_test,
                              os.path.join(ARTIFACTS_DIR, 'confusion_matrix.png'))
        plot_roc_curve(best_model, X_test_feat, y_test,
                       os.path.join(ARTIFACTS_DIR, 'roc_curve.png'))
        plot_precision_recall_curve(best_model, X_test_feat, y_test,
                                    os.path.join(ARTIFACTS_DIR, 'pr_curve.png'))
        plot_top_keywords(preprocessor, best_model_raw if best_name == 'linear_svc' else best_model,
                          os.path.join(ARTIFACTS_DIR, 'top_keywords.png'))

        with open(RESULTS_FILE, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n{'=' * 60}")
        print(f"BEST MODEL: {best_name}")
        print(f"Selected by CV F1 (spam): {best_score:.4f}")
        print(f"{'=' * 60}")
        print("\nAll models (ranked by CV F1 spam):")
        ranked = sorted(
            [(n, r) for n, r in results.items() if 'error' not in r],
            key=lambda x: x[1]['cv_f1_spam_mean'], reverse=True
        )
        for name, res in ranked:
            print(f"  {name}: CV_spam={res['cv_f1_spam_mean']:.4f} | Test_spam={res['test_f1_spam']:.4f} | Recall_spam={res['recall_spam']:.4f}")
        print(f"\nArtifacts saved to '{ARTIFACTS_DIR}/'")
        print("  - model.pkl (best classifier" + (", calibrated" if best_name == 'linear_svc' else "") + ")")
        print("  - vectorizer.pkl (preprocessor)")
        print("  - results.json")
        print("  - X_test.npz / y_test.npy (for dynamic UI plots)")
        print("  - confusion_matrix.png")
        print("  - roc_curve.png")
        print("  - pr_curve.png")
        print("  - top_keywords.png")
    else:
        print("ERROR: No model trained successfully.")

    return results, best_name, best_score


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else None
    run(path)
