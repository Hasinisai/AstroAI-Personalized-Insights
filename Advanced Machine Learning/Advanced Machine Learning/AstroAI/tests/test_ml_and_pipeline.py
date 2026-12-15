"""
End-to-End Integration Tests for ML Inference and Model Evaluation
"""

import pytest
import os
import numpy as np

from config import MODEL_FILES, MODEL_RESULTS_PATH, FEATURE_NAMES_PATH
from src.ml.predict import predict, load_model
from src.ml.evaluate import load_results
from src.data.preprocessing import preprocess_single_sample


@pytest.fixture
def sample_chart():
    return {
        "sun_sign": "Leo",
        "moon_sign": "Aries",
        "mercury_sign": "Leo",
        "venus_sign": "Cancer",
        "mars_sign": "Sagittarius",
        "jupiter_sign": "Aries",
        "saturn_sign": "Capricorn",
        "ascendant_sign": "Leo",
        "sun_house": 1,
        "moon_house": 9,
        "mercury_house": 1,
        "venus_house": 12,
        "mars_house": 5,
        "jupiter_house": 9,
        "saturn_house": 6,
        "fire_count": 5,
        "earth_count": 1,
        "air_count": 0,
        "water_count": 1,
        "cardinal_count": 2,
        "fixed_count": 2,
        "mutable_count": 3,
        "sun_moon_same_element": 1,
        "venus_mars_same_element": 0,
        "dominant_element": "Fire",
        "dominant_modality": "Mutable",
    }


def test_models_exist():
    for name, path in MODEL_FILES.items():
        assert os.path.exists(path), f"Missing model file: {path}"


def test_predict_random_forest(sample_chart):
    res = predict("random_forest", sample_chart)
    assert "predicted_category" in res
    assert "confidence" in res
    assert "probabilities" in res
    assert 0.0 <= res["confidence"] <= 1.0


def test_predict_xgboost(sample_chart):
    res = predict("xgboost", sample_chart)
    assert res["predicted_category"] in ["Personality", "Career", "Relationships", "General"]
    assert len(res["probabilities"]) == 4


def test_predict_neural_network(sample_chart):
    from src.ml.neural_network import TENSORFLOW_AVAILABLE
    if not TENSORFLOW_AVAILABLE:
        pytest.skip("TensorFlow is unavailable or incompatible with NumPy 2.x in this environment.")
    res = predict("neural_network", sample_chart)
    assert "predicted_category" in res
    assert sum(res["probabilities"].values()) == pytest.approx(1.0, rel=1e-2)


def test_model_results_json():
    results = load_results(MODEL_RESULTS_PATH)
    assert "best_model" in results
    assert "comparison_table" in results
    assert len(results["comparison_table"]) == 5
