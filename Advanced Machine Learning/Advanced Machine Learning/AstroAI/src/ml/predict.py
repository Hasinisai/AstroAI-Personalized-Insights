"""
Prediction Module
=================
Loads trained models and preprocessing artefacts, transforms new input
features using the **same** pipeline used during training, and returns
class probabilities and predicted categories.

Supports automatic best-model selection so user-facing inference always
runs the highest validated accuracy model.
"""

import os
import sys
from typing import Optional, Union, Dict, Any
import joblib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import MODEL_FILES, MODELS_DIR
from src.data.preprocessing import preprocess_single_sample, load_preprocessing_artefacts
from src.ml.model_manager import (
    get_best_model,
    get_best_model_info,
    MODEL_DISPLAY_NAMES,
)


def load_model(model_name: str):
    """
    Load a trained model by its key name.

    Parameters
    ----------
    model_name : one of 'random_forest', 'adaboost', 'gradient_boosting',
                 'xgboost', 'neural_network'

    Returns
    -------
    fitted model object
    """
    path = MODEL_FILES.get(model_name)
    if path is None:
        raise ValueError(f"Unknown model name: {model_name}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model '{model_name}' not found at {path}. "
            "Train models first: python -m src.ml.train_models"
        )

    if model_name == "neural_network":
        from src.ml.neural_network import TENSORFLOW_AVAILABLE, load_neural_network
        if not TENSORFLOW_AVAILABLE:
            raise RuntimeError(
                "TensorFlow is not available in the current environment. "
                "The neural network model cannot be loaded. "
                "Try a scikit-learn model instead."
            )
        return load_neural_network(path)
    else:
        return joblib.load(path)


def predict(
    model_name_or_sample: Union[str, dict, None] = None,
    sample_dict: Optional[dict] = None,
) -> dict:
    """
    Run prediction on a single birth-chart feature dict.
    If model_name is omitted or None, automatically selects and loads
    the best validated model.

    Supports:
        predict("xgboost", sample_dict)
        predict(sample_dict=sample_dict)
        predict(sample_dict)
        predict(None, sample_dict)
    """
    # Disambiguate arguments
    if isinstance(model_name_or_sample, dict) and sample_dict is None:
        sample = model_name_or_sample
        model_name = None
    elif isinstance(model_name_or_sample, str):
        model_name = model_name_or_sample
        sample = sample_dict
    else:
        model_name = None
        sample = sample_dict

    if sample is None:
        raise ValueError("A sample dictionary of birth-chart features must be provided for prediction.")

    # Determine model and metadata
    best_key, best_acc, best_disp = get_best_model_info()
    if model_name is None:
        active_model_name = best_key
        active_accuracy = best_acc
        active_disp_name = best_disp
    else:
        active_model_name = model_name
        active_disp_name = MODEL_DISPLAY_NAMES.get(model_name, model_name.replace("_", " ").title())
        active_accuracy = best_acc if model_name == best_key else None

    model = load_model(active_model_name)
    X, le, feat_names = preprocess_single_sample(sample)

    is_keras = active_model_name == "neural_network"

    if is_keras:
        proba = model.predict(X, verbose=0)[0]
    else:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
        else:
            pred = model.predict(X)[0]
            proba = np.zeros(len(le.classes_))
            proba[pred] = 1.0

    pred_idx = int(np.argmax(proba))
    pred_class = le.inverse_transform([pred_idx])[0]

    prob_dict = {
        le.inverse_transform([i])[0]: round(float(proba[i]), 4)
        for i in range(len(le.classes_))
    }

    return {
        "predicted_category": pred_class,
        "confidence": round(float(proba[pred_idx]), 4),
        "probabilities": prob_dict,
        "model_used": active_model_name,
        "model_display_name": active_disp_name,
        "model_accuracy": active_accuracy,
    }


def predict_best_model(sample_dict: dict) -> dict:
    """Explicit convenience function to predict using the dynamically determined best model."""
    return predict(None, sample_dict)


def get_available_models() -> list:
    """Return list of model keys whose files exist on disk."""
    available = []
    for key, path in MODEL_FILES.items():
        if os.path.exists(path):
            available.append(key)
    return available


def chart_to_feature_dict(chart_result) -> dict:
    """
    Convert a BirthChartResult into the feature dict expected
    by the preprocessing pipeline.
    """
    if hasattr(chart_result, "to_dict"):
        return chart_result.to_dict()

    from src.astrology.zodiac import compute_element_distribution, compute_modality_distribution, get_element

    planets = chart_result.planets
    houses = chart_result.planet_houses

    signs = [p["sign"] for p in planets.values()]
    elem_dist = compute_element_distribution(signs)
    mod_dist = compute_modality_distribution(signs)

    d = {
        "sun_sign": planets.get("Sun", {}).get("sign", "Aries"),
        "moon_sign": planets.get("Moon", {}).get("sign", "Cancer"),
        "ascendant_sign": chart_result.ascendant_sign or "Aries",
        "mercury_sign": planets.get("Mercury", {}).get("sign", "Gemini"),
        "venus_sign": planets.get("Venus", {}).get("sign", "Libra"),
        "mars_sign": planets.get("Mars", {}).get("sign", "Aries"),
        "jupiter_sign": planets.get("Jupiter", {}).get("sign", "Sagittarius"),
        "saturn_sign": planets.get("Saturn", {}).get("sign", "Capricorn"),
        "sun_house": houses.get("Sun", 1),
        "moon_house": houses.get("Moon", 4),
        "venus_house": houses.get("Venus", 7),
        "mars_house": houses.get("Mars", 1),
        "jupiter_house": houses.get("Jupiter", 9),
        "saturn_house": houses.get("Saturn", 10),
        "fire_count": elem_dist.get("Fire", 0),
        "earth_count": elem_dist.get("Earth", 0),
        "air_count": elem_dist.get("Air", 0),
        "water_count": elem_dist.get("Water", 0),
        "cardinal_count": mod_dist.get("Cardinal", 0),
        "fixed_count": mod_dist.get("Fixed", 0),
        "mutable_count": mod_dist.get("Mutable", 0),
        "sun_moon_same_element": int(
            planets.get("Sun", {}).get("sign", "") in
            [s for e, ss in __import__('config').ELEMENTS.items()
             if planets.get("Moon", {}).get("sign", "") in ss
             for s in ss]
        ),
        "venus_mars_same_element": int(
            planets.get("Venus", {}).get("sign", "") in
            [s for e, ss in __import__('config').ELEMENTS.items()
             if planets.get("Mars", {}).get("sign", "") in ss
             for s in ss]
        ),
        "dominant_element": max(elem_dist, key=elem_dist.get) if elem_dist else "Fire",
        "dominant_modality": max(mod_dist, key=mod_dist.get) if mod_dist else "Cardinal",
    }
    return d
