"""
Model Training Script
=====================
Trains all five ML models, evaluates them, and saves everything to disk.

Models trained:
  1. Random Forest         (Ensemble – bagging)
  2. AdaBoost              (Ensemble – boosting, weak learners)
  3. Gradient Boosting     (Ensemble – sequential residual learning)
  4. XGBoost               (Gradient boosting + regularisation)
  5. Neural Network        (Keras feedforward, softmax output)

Run:
    python -m src.ml.train_models
"""

import os
import sys
import time
import joblib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import (
    MODEL_FILES,
    MODELS_DIR,
    RANDOM_FOREST_PARAMS,
    ADABOOST_PARAMS,
    GRADIENT_BOOSTING_PARAMS,
    XGBOOST_PARAMS,
    RAW_DATASET_PATH,
)
from src.data.dataset_generator import generate_dataset
from src.data.preprocessing import prepare_train_test
from src.ml.evaluate import compare_models, evaluate_model, save_results


if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _train_sklearn(name, ModelClass, params, X_train, y_train, save_path):
    """Train a scikit-learn model, time it, and save."""
    print(f"\n  Training {name} ...")
    model = ModelClass(**params)
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print(f"    [OK] {name} trained in {elapsed:.2f}s -> {save_path}")
    return model, elapsed


def train_all():
    """Full training pipeline."""
    print("=" * 60)
    print("  AstroAI – Model Training Pipeline")
    print("=" * 60)

    # 1. Generate dataset if missing
    if not os.path.exists(RAW_DATASET_PATH):
        print("\n⚙ Dataset not found – generating …")
        generate_dataset()

    # 2. Preprocess
    print("\n⚙ Preprocessing …")
    X_train, X_test, y_train, y_test, le, feat_names = prepare_train_test()
    num_classes = len(le.classes_)
    print(f"  Train size : {X_train.shape[0]}")
    print(f"  Test  size : {X_test.shape[0]}")
    print(f"  Features   : {X_train.shape[1]}")
    print(f"  Classes    : {list(le.classes_)}")

    results = []

    # ── 1. Random Forest ──────────────────────────────────────────────
    from sklearn.ensemble import RandomForestClassifier
    rf_model, rf_time = _train_sklearn(
        "Random Forest", RandomForestClassifier,
        RANDOM_FOREST_PARAMS, X_train, y_train,
        MODEL_FILES["random_forest"],
    )
    results.append(evaluate_model("Random Forest", rf_model, X_test, y_test, rf_time))

    # ── 2. AdaBoost ───────────────────────────────────────────────────
    from sklearn.ensemble import AdaBoostClassifier
    ada_model, ada_time = _train_sklearn(
        "AdaBoost", AdaBoostClassifier,
        ADABOOST_PARAMS, X_train, y_train,
        MODEL_FILES["adaboost"],
    )
    results.append(evaluate_model("AdaBoost", ada_model, X_test, y_test, ada_time))

    # ── 3. Gradient Boosting ──────────────────────────────────────────
    from sklearn.ensemble import GradientBoostingClassifier
    gb_model, gb_time = _train_sklearn(
        "Gradient Boosting", GradientBoostingClassifier,
        GRADIENT_BOOSTING_PARAMS, X_train, y_train,
        MODEL_FILES["gradient_boosting"],
    )
    results.append(evaluate_model("Gradient Boosting", gb_model, X_test, y_test, gb_time))

    # ── 4. XGBoost ────────────────────────────────────────────────────
    try:
        from xgboost import XGBClassifier
        xgb_model, xgb_time = _train_sklearn(
            "XGBoost", XGBClassifier,
            XGBOOST_PARAMS, X_train, y_train,
            MODEL_FILES["xgboost"],
        )
        results.append(evaluate_model("XGBoost", xgb_model, X_test, y_test, xgb_time))
    except ImportError:
        print("\n  [!] XGBoost not installed - skipping.")
        print("    Install with:  pip install xgboost")

    # ── 5. Neural Network ─────────────────────────────────────────────
    try:
        from src.ml.neural_network import TENSORFLOW_AVAILABLE, train_neural_network
        if not TENSORFLOW_AVAILABLE:
            print("\n  [!] TensorFlow is not available (incompatible with current NumPy). Skipping Neural Network.")
        else:
            print("\n  Training Neural Network ...")
            t0 = time.time()
            nn_model, nn_history = train_neural_network(
                X_train, y_train, X_test, y_test, num_classes
            )
            nn_time = time.time() - t0
            results.append(evaluate_model(
                "Neural Network", nn_model, X_test, y_test, nn_time, is_keras=True
            ))
    except (ImportError, SystemError, Exception) as e:
        print(f"\n  [!] Neural Network skipped: {e}")

    # ── Compare & save ────────────────────────────────────────────────
    comparison = compare_models(results)
    save_results(comparison)

    # ── Print summary ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Training Summary")
    print("=" * 60)
    print(f"  {'Model':<22} {'Accuracy':>8}  {'F1':>6}  {'Time':>7}")
    print("  " + "-" * 50)
    for r in results:
        print(
            f"  {r['model_name']:<22} "
            f"{r['accuracy']:>8.4f}  "
            f"{r['f1_score']:>6.4f}  "
            f"{r['training_time']:>6.2f}s"
        )
    print(f"\n  [BEST] Top model (by F1): {comparison['best_model']}")
    print("=" * 60)


if __name__ == "__main__":
    train_all()
