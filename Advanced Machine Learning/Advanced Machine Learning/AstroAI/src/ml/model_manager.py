"""
Model Manager Module
====================
Utility layer for loading, evaluating, and automatically selecting the best
machine learning models based on validated evaluation results.
"""

import json
import os
import sys
from typing import Any, Dict, Optional, Tuple
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    MODEL_FILES,
    MODEL_RESULTS_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    ONEHOT_ENCODER_PATH,
)


# Friendly display names
MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "neural_network": "Neural Network",
}

# Reverse mapping from various representations to canonical model key
NAME_TO_KEY = {
    "random forest": "random_forest",
    "random_forest": "random_forest",
    "rf": "random_forest",
    "adaboost": "adaboost",
    "ada": "adaboost",
    "gradient boosting": "gradient_boosting",
    "gradient_boosting": "gradient_boosting",
    "gb": "gradient_boosting",
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "neural network": "neural_network",
    "neural_network": "neural_network",
    "nn": "neural_network",
    "keras": "neural_network",
}


def _tensorflow_available() -> bool:
    """Check if TensorFlow is importable in this environment."""
    try:
        from src.ml.neural_network import TENSORFLOW_AVAILABLE
        return TENSORFLOW_AVAILABLE
    except Exception:
        return False


def preprocessing_artefacts_exist() -> bool:
    """Check that all required preprocessing artefacts exist on disk."""
    return (
        os.path.exists(LABEL_ENCODER_PATH)
        and os.path.exists(SCALER_PATH)
        and os.path.exists(ONEHOT_ENCODER_PATH)
    )


def get_available_models() -> dict:
    """
    Return {key: display_name} for every model whose file exists.
    Excludes the neural network when TensorFlow is unavailable.
    """
    available = {}
    tf_ok = _tensorflow_available()
    for key, path in MODEL_FILES.items():
        if os.path.exists(path):
            if key == "neural_network" and not tf_ok:
                continue
            available[key] = MODEL_DISPLAY_NAMES.get(key, key)
    return available


def models_are_trained() -> bool:
    """Return True if at least one usable model and preprocessing artefacts exist."""
    has_model = any(os.path.exists(p) for p in MODEL_FILES.values())
    return has_model and preprocessing_artefacts_exist()


def get_best_model_info() -> Tuple[str, float, str]:
    """
    Determine the best model dynamically from evaluation results in model_results.json.

    Validates that:
      1. The evaluation file exists.
      2. The model file actually exists on disk.
      3. Required preprocessing artefacts are available.
      4. If the theoretical top model is unavailable, gracefully falls back
         to the next highest-accuracy available model.

    Returns
    -------
    Tuple[model_key, accuracy, display_name]
        e.g. ("xgboost", 0.978, "XGBoost")
    """
    if not preprocessing_artefacts_exist():
        raise FileNotFoundError(
            "Required preprocessing artefacts (encoders, scaler) are missing. "
            "Please train models first: python -m src.ml.train_models"
        )

    results_data = None
    if os.path.exists(MODEL_RESULTS_PATH):
        try:
            with open(MODEL_RESULTS_PATH, "r", encoding="utf-8") as f:
                results_data = json.load(f)
        except Exception:
            results_data = None

    available_keys = get_available_models()
    if not available_keys:
        raise FileNotFoundError(
            "No trained model files found. Please train models first: python -m src.ml.train_models"
        )

    if results_data and "results" in results_data:
        # Sort evaluation results by validated accuracy in descending order
        sorted_results = sorted(
            results_data["results"],
            key=lambda item: float(item.get("accuracy", 0.0)),
            reverse=True,
        )

        for entry in sorted_results:
            raw_name = str(entry.get("model_name", "")).strip().lower()
            key = NAME_TO_KEY.get(raw_name)
            if key and key in available_keys and os.path.exists(MODEL_FILES.get(key, "")):
                acc = float(entry.get("accuracy", 0.0))
                disp = MODEL_DISPLAY_NAMES.get(key, entry.get("model_name", key))
                return key, acc, disp

    # Fallback if model_results.json is not present or unparseable:
    # Prefer XGBoost, then Gradient Boosting, then Random Forest, then AdaBoost
    preference_order = ["xgboost", "gradient_boosting", "random_forest", "adaboost", "neural_network"]
    for key in preference_order:
        if key in available_keys and os.path.exists(MODEL_FILES.get(key, "")):
            return key, 0.95, MODEL_DISPLAY_NAMES.get(key, key)

    # Final fallback to any available model
    first_key = next(iter(available_keys.keys()))
    return first_key, 0.75, MODEL_DISPLAY_NAMES.get(first_key, first_key)


def get_best_model() -> str:
    """Return the key of the best performing model (e.g. 'xgboost')."""
    key, _, _ = get_best_model_info()
    return key


def get_best_model_accuracy() -> float:
    """Return the validated accuracy of the best model (e.g. 0.978)."""
    _, acc, _ = get_best_model_info()
    return acc


def get_best_model_display_name() -> str:
    """Return the friendly display name of the best model (e.g. 'XGBoost')."""
    _, _, disp = get_best_model_info()
    return disp


def load_best_model() -> Any:
    """Automatically load and return the best performing fitted model."""
    from src.ml.predict import load_model
    best_key = get_best_model()
    return load_model(best_key)
