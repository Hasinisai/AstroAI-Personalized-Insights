"""
Model Evaluation Module
=======================
Calculates classification metrics for all trained models and generates
comparison data.

Metrics computed:
  - Accuracy
  - Precision  (macro-averaged)
  - Recall     (macro-averaged)
  - F1-score   (macro-averaged)
  - Confusion matrix
  - Training time (provided by caller)
"""

import json
import os
import sys
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import MODEL_RESULTS_PATH


def evaluate_model(
    model_name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    training_time: float,
    is_keras: bool = False,
) -> dict:
    """
    Evaluate a single model and return a results dict.

    Parameters
    ----------
    model_name    : human-readable name (e.g. 'Random Forest')
    model         : fitted model with .predict()
    X_test        : test features
    y_test        : true labels
    training_time : seconds spent training
    is_keras      : True for Keras models (uses argmax on predict)

    Returns
    -------
    dict with accuracy, precision, recall, f1, confusion_matrix, time
    """
    if is_keras:
        y_prob = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
    else:
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "training_time": round(training_time, 3),
        "confusion_matrix": cm,
        "classification_report": report,
    }


def compare_models(results_list: list) -> dict:
    """
    Compare multiple model results and pick the best by F1-score.

    Parameters
    ----------
    results_list : list of dicts from evaluate_model()

    Returns
    -------
    dict with 'results', 'best_model', 'comparison_table'
    """
    if not results_list:
        return {"results": [], "best_model": None, "comparison_table": []}

    best = max(results_list, key=lambda r: r["f1_score"])

    table = []
    for r in results_list:
        table.append({
            "Model": r["model_name"],
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1_score"],
            "Training Time (s)": r["training_time"],
        })

    return {
        "results": results_list,
        "best_model": best["model_name"],
        "comparison_table": table,
    }


def save_results(comparison: dict, path: str = MODEL_RESULTS_PATH):
    """Save comparison results to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Model results saved → {path}")


def load_results(path: str = MODEL_RESULTS_PATH) -> dict:
    """Load saved comparison results from JSON."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model results not found at {path}. "
            "Train models first:  python -m src.ml.train_models"
        )
    with open(path) as f:
        return json.load(f)
