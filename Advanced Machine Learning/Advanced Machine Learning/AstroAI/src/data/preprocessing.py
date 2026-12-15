"""
Data Preprocessing Module
=========================
Loads the raw astrology dataset, encodes features, scales where needed,
splits into train/test, and saves all preprocessing artefacts so the
same pipeline can be reused at inference time.

Key design decisions:
- OneHotEncoder for categorical sign/element/modality columns.
- StandardScaler for numerical columns (used by the neural network).
- LabelEncoder for the multi-class target.
- Stratified train/test split to maintain class balance.
- All fitted encoders/scalers are saved to disk so inference uses the
  *same* transformations – no data leakage.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import (
    RAW_DATASET_PATH,
    PROCESSED_DATASET_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    ONEHOT_ENCODER_PATH,
    FEATURE_NAMES_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    TEST_SIZE,
)


# Columns used as ML features
CATEGORICAL_FEATURE_COLS = [
    "sun_sign", "moon_sign", "ascendant_sign",
    "mercury_sign", "venus_sign", "mars_sign",
    "jupiter_sign", "saturn_sign",
    "dominant_element", "dominant_modality",
]

NUMERICAL_FEATURE_COLS = [
    "sun_house", "moon_house", "venus_house",
    "mars_house", "jupiter_house", "saturn_house",
    "fire_count", "earth_count", "air_count", "water_count",
    "cardinal_count", "fixed_count", "mutable_count",
    "sun_moon_same_element", "venus_mars_same_element",
]

TARGET_COL = "interpretation_category"


def load_dataset(path: str = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run:  python -m src.data.dataset_generator"
        )
    return pd.read_csv(path)


def preprocess(
    df: pd.DataFrame,
    fit: bool = True,
    label_encoder: LabelEncoder = None,
    onehot_encoder: OneHotEncoder = None,
    scaler: StandardScaler = None,
):
    """
    Preprocess the dataframe.

    Parameters
    ----------
    df              : raw dataframe
    fit             : if True, fit encoders on this data (training);
                      if False, use the provided pre-fitted encoders (inference)
    label_encoder   : pre-fitted LabelEncoder (inference mode)
    onehot_encoder  : pre-fitted OneHotEncoder (inference mode)
    scaler          : pre-fitted StandardScaler (inference mode)

    Returns
    -------
    X               : np.ndarray – encoded feature matrix
    y               : np.ndarray – encoded target labels (None if target col missing)
    label_encoder   : fitted LabelEncoder
    onehot_encoder  : fitted OneHotEncoder
    scaler          : fitted StandardScaler
    feature_names   : list of feature names after encoding
    """
    # ── Validate & normalize features for inference ───────────────────
    if not fit:
        from src.data.validation import validate_inference_features
        df = validate_inference_features(df)

    # ── Handle missing values ─────────────────────────────────────────
    for col in CATEGORICAL_FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    for col in NUMERICAL_FEATURE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Encode target ─────────────────────────────────────────────────
    y = None
    if TARGET_COL in df.columns:
        if fit:
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(df[TARGET_COL])
        else:
            y = label_encoder.transform(df[TARGET_COL])

    # ── Categorical features ──────────────────────────────────────────
    if fit:
        cat_cols_present = [c for c in CATEGORICAL_FEATURE_COLS if c in df.columns]
        cat_data = df[cat_cols_present].values if cat_cols_present else np.empty((len(df), 0))
        onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_encoded = onehot_encoder.fit_transform(cat_data) if cat_cols_present else np.empty((len(df), 0))
        ohe_cols = cat_cols_present
    else:
        cat_df = df[CATEGORICAL_FEATURE_COLS]
        expected_cat_count = getattr(onehot_encoder, "n_features_in_", len(CATEGORICAL_FEATURE_COLS))
        if cat_df.shape[1] != expected_cat_count:
            raise ValueError(
                f"Feature count mismatch: OneHotEncoder expects {expected_cat_count} features "
                f"({CATEGORICAL_FEATURE_COLS}), but input has {cat_df.shape[1]} features ({list(cat_df.columns)})."
            )
        cat_encoded = onehot_encoder.transform(cat_df.values)
        ohe_cols = CATEGORICAL_FEATURE_COLS

    # ── Numerical features ────────────────────────────────────────────
    if fit:
        num_cols_present = [c for c in NUMERICAL_FEATURE_COLS if c in df.columns]
        num_data = df[num_cols_present].values.astype(float) if num_cols_present else np.empty((len(df), 0))
        scaler = StandardScaler()
        num_scaled = scaler.fit_transform(num_data) if num_cols_present else np.empty((len(df), 0))
        scaled_cols = num_cols_present
    else:
        num_df = df[NUMERICAL_FEATURE_COLS]
        expected_num_count = getattr(scaler, "n_features_in_", len(NUMERICAL_FEATURE_COLS))
        if num_df.shape[1] != expected_num_count:
            raise ValueError(
                f"Feature count mismatch: StandardScaler expects {expected_num_count} features "
                f"({NUMERICAL_FEATURE_COLS}), but input has {num_df.shape[1]} features ({list(num_df.columns)})."
            )
        num_scaled = scaler.transform(num_df.values.astype(float))
        scaled_cols = NUMERICAL_FEATURE_COLS

    # ── Combine ───────────────────────────────────────────────────────
    X = np.hstack([cat_encoded, num_scaled])

    # Feature names after encoding
    if ohe_cols:
        ohe_names = list(onehot_encoder.get_feature_names_out(ohe_cols))
    else:
        ohe_names = []
    feature_names = ohe_names + scaled_cols

    return X, y, label_encoder, onehot_encoder, scaler, feature_names


def prepare_train_test(
    df: pd.DataFrame = None,
    save_artefacts: bool = True,
):
    """
    Full pipeline: load → preprocess → split → save artefacts.

    Returns
    -------
    X_train, X_test, y_train, y_test, label_encoder, feature_names
    """
    if df is None:
        df = load_dataset()

    X, y, le, ohe, sc, feat_names = preprocess(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    if save_artefacts:
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(le, LABEL_ENCODER_PATH)
        joblib.dump(ohe, ONEHOT_ENCODER_PATH)
        joblib.dump(sc, SCALER_PATH)
        joblib.dump(feat_names, FEATURE_NAMES_PATH)
        print(f"  Saved label encoder  → {LABEL_ENCODER_PATH}")
        print(f"  Saved OHE encoder    → {ONEHOT_ENCODER_PATH}")
        print(f"  Saved scaler         → {SCALER_PATH}")
        print(f"  Saved feature names  → {FEATURE_NAMES_PATH}")

    return X_train, X_test, y_train, y_test, le, feat_names


def load_preprocessing_artefacts():
    """Load saved preprocessing objects for inference."""
    le = joblib.load(LABEL_ENCODER_PATH)
    ohe = joblib.load(ONEHOT_ENCODER_PATH)
    sc = joblib.load(SCALER_PATH)
    feat_names = joblib.load(FEATURE_NAMES_PATH)
    return le, ohe, sc, feat_names


def preprocess_single_sample(sample_dict: dict):
    """
    Preprocess a single sample dict (from birth chart) for prediction.
    Uses saved encoders — never fits new ones.
    """
    le, ohe, sc, feat_names = load_preprocessing_artefacts()
    df = pd.DataFrame([sample_dict])
    X, _, _, _, _, _ = preprocess(df, fit=False, label_encoder=le,
                                   onehot_encoder=ohe, scaler=sc)
    return X, le, feat_names
