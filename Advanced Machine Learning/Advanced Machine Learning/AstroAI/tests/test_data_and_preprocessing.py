"""
Unit Tests for Dataset Generation and Feature Preprocessing
"""

import pytest
import os
import pandas as pd
import numpy as np

from src.data.dataset_generator import generate_dataset
from src.data.preprocessing import preprocess, prepare_train_test


def test_synthetic_dataset_generation():
    df = generate_dataset(n_samples=50, seed=42)
    assert len(df) == 50
    assert "sun_sign" in df.columns
    assert "moon_sign" in df.columns
    assert "interpretation_category" in df.columns
    assert "fire_count" in df.columns
    assert df["interpretation_category"].nunique() >= 2


def test_preprocessing_pipeline():
    df = generate_dataset(n_samples=100, seed=42)
    X, y, le, ohe, scaler, feat_names = preprocess(df, fit=True)
    
    assert X.shape[0] == 100
    assert len(y) == 100
    assert len(feat_names) == X.shape[1]
    assert np.all(np.isfinite(X))


def test_prepare_train_test_split():
    df = generate_dataset(n_samples=100, seed=42)
    X_train, X_test, y_train, y_test, le, feat_names = prepare_train_test(df, save_artefacts=False)
    assert X_train.shape[0] == 80
    assert X_test.shape[0] == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_birth_chart_to_dict_contains_all_expected_features():
    from src.astrology.birth_chart import generate_birth_chart
    import datetime
    chart = generate_birth_chart(datetime.date(1990, 1, 1), datetime.time(12, 0), city="London")
    d = chart.to_dict()
    
    from src.data.preprocessing import CATEGORICAL_FEATURE_COLS, NUMERICAL_FEATURE_COLS
    for cat_col in CATEGORICAL_FEATURE_COLS:
        assert cat_col in d, f"Missing categorical feature {cat_col} in chart.to_dict()"
    for num_col in NUMERICAL_FEATURE_COLS:
        assert num_col in d, f"Missing numerical feature {num_col} in chart.to_dict()"
    
    assert d["dominant_element"] in ["Fire", "Earth", "Air", "Water"]
    assert d["dominant_modality"] in ["Cardinal", "Fixed", "Mutable"]


def test_regression_8_feature_inference_mismatch():
    """
    Regression test for:
    'Inference error: X has 8 features, but OneHotEncoder is expecting 10 features as input.'
    
    When an input containing only the 8 base signs is supplied to inference,
    the preprocessing pipeline must restore derived categorical features (dominant_element,
    dominant_modality) and numerical aspect features using the feature-engineering rules,
    allowing OneHotEncoder to receive all 10 expected features without mismatch.
    """
    from src.data.preprocessing import preprocess_single_sample
    from src.ml.predict import predict

    eight_feature_input = {
        "sun_sign": "Leo",
        "moon_sign": "Aries",
        "ascendant_sign": "Leo",
        "mercury_sign": "Leo",
        "venus_sign": "Cancer",
        "mars_sign": "Sagittarius",
        "jupiter_sign": "Aries",
        "saturn_sign": "Capricorn",
    }
    
    # Preprocessing must succeed and produce expected feature vector
    X, le, feat_names = preprocess_single_sample(eight_feature_input)
    assert X.shape[0] == 1
    assert X.shape[1] == len(feat_names)

    # Downstream prediction must execute cleanly through the exact inference code path
    res = predict("random_forest", eight_feature_input)
    assert res["predicted_category"] in ["Personality", "Career", "Relationships", "General"]
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["probabilities"]) == 4


def test_validation_diagnostic_on_missing_base_features():
    """
    Validation must raise a clear diagnostic error when essential base features are missing,
    detailing expected vs actual schemas.
    """
    from src.data.validation import validate_inference_features
    invalid_input = {"sun_sign": "Leo"}  # Missing 7 other base signs
    
    with pytest.raises(ValueError) as excinfo:
        validate_inference_features(invalid_input)
    
    assert "Inference validation failed" in str(excinfo.value)
    assert "Missing required base astrological feature" in str(excinfo.value)
