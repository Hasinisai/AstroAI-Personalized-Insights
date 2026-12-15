"""
Data Validation Module
======================
Provides validation utilities for the astrology dataset and user inputs.
"""

import datetime
from typing import Optional, Tuple

import pandas as pd

from config import ZODIAC_SIGNS, INTERPRETATION_CATEGORIES, ELEMENTS, MODALITIES
from src.astrology.zodiac import get_element, get_modality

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


def validate_birth_date(date_val) -> Tuple[bool, str]:
    """Validate the birth date."""
    if date_val is None:
        return False, "Birth date is required."
    if isinstance(date_val, str):
        try:
            date_val = datetime.date.fromisoformat(date_val)
        except ValueError:
            return False, "Invalid date format. Use YYYY-MM-DD."
    if date_val > datetime.date.today():
        return False, "Birth date cannot be in the future."
    if date_val.year < 1900:
        return False, "Birth year must be 1900 or later for accurate ephemeris data."
    return True, "Valid."


def validate_birth_time(time_val) -> Tuple[bool, str]:
    """Validate the birth time (optional – None is acceptable)."""
    if time_val is None:
        return True, "No time provided – noon will be used."
    if isinstance(time_val, str):
        try:
            datetime.time.fromisoformat(time_val)
        except ValueError:
            return False, "Invalid time format. Use HH:MM."
    return True, "Valid."


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, list]:
    """
    Validate the generated dataset for completeness.

    Returns
    -------
    (is_valid, list_of_issues)
    """
    issues = []

    if df.empty:
        issues.append("Dataset is empty.")
        return False, issues

    # Check required columns
    required = ["sun_sign", "moon_sign", "interpretation_category"]
    for col in required:
        if col not in df.columns:
            issues.append(f"Missing required column: {col}")

    # Check target classes
    if "interpretation_category" in df.columns:
        actual_classes = set(df["interpretation_category"].unique())
        expected = set(INTERPRETATION_CATEGORIES)
        missing = expected - actual_classes
        if missing:
            issues.append(f"Missing target classes: {missing}")

    # Check sign validity
    sign_cols = [c for c in df.columns if c.endswith("_sign")]
    for col in sign_cols:
        invalid = set(df[col].dropna().unique()) - set(ZODIAC_SIGNS) - {"Unknown"}
        if invalid:
            issues.append(f"Column '{col}' has invalid signs: {invalid}")

    # Check for missing values
    missing_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100
    if missing_pct > 5:
        issues.append(f"High missing value rate: {missing_pct:.1f}%")

    return len(issues) == 0, issues


def validate_inference_features(data) -> pd.DataFrame:
    """
    Validate feature count, names, order, and data types before inference.
    
    If derived astrological features (dominant element/modality, counts, aspect matches)
    are missing from an input containing base signs, restores them using exact
    feature-engineering logic from dataset_generator.py.
    
    Returns
    -------
    pd.DataFrame with exactly CATEGORICAL_FEATURE_COLS + NUMERICAL_FEATURE_COLS in order.
    
    Raises
    ------
    ValueError:
        If required base features are missing, invalid, or schema cannot be validated.
    """
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError(f"Expected dict or pd.DataFrame for inference features, got {type(data).__name__}")

    base_signs = [
        "sun_sign", "moon_sign", "ascendant_sign",
        "mercury_sign", "venus_sign", "mars_sign",
        "jupiter_sign", "saturn_sign",
    ]
    missing_base = [col for col in base_signs if col not in df.columns]
    if missing_base:
        raise ValueError(
            f"Inference validation failed: Missing required base astrological feature(s): {missing_base}. "
            f"Expected base signs: {base_signs}. Actual columns present: {list(df.columns)}"
        )

    # Validate zodiac signs values
    for col in base_signs:
        for idx, val in df[col].items():
            if val not in ZODIAC_SIGNS and val != "Unknown":
                raise ValueError(
                    f"Invalid zodiac sign '{val}' in column '{col}'. Valid signs are: {ZODIAC_SIGNS}"
                )

    # 1. Restore element counts if missing or null
    for elem in ["Fire", "Earth", "Air", "Water"]:
        col = f"{elem.lower()}_count"
        if col not in df.columns or df[col].isnull().any():
            df[col] = df.apply(
                lambda r: sum(1 for c in base_signs if get_element(str(r[c])) == elem),
                axis=1
            )
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # 2. Restore modality counts if missing or null
    for mod in ["Cardinal", "Fixed", "Mutable"]:
        col = f"{mod.lower()}_count"
        if col not in df.columns or df[col].isnull().any():
            df[col] = df.apply(
                lambda r: sum(1 for c in base_signs if get_modality(str(r[c])) == mod),
                axis=1
            )
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # 3. Restore dominant_element if missing or null
    elem_cols = ["fire_count", "earth_count", "air_count", "water_count"]
    if "dominant_element" not in df.columns or df["dominant_element"].isnull().any():
        df["dominant_element"] = df[elem_cols].idxmax(axis=1).str.replace("_count", "").str.title()
    else:
        valid_elements = {"Fire", "Earth", "Air", "Water"}
        for val in df["dominant_element"]:
            if val not in valid_elements:
                raise ValueError(f"Invalid dominant_element '{val}'. Expected one of {valid_elements}")

    # 4. Restore dominant_modality if missing or null
    mod_cols = ["cardinal_count", "fixed_count", "mutable_count"]
    if "dominant_modality" not in df.columns or df["dominant_modality"].isnull().any():
        df["dominant_modality"] = df[mod_cols].idxmax(axis=1).str.replace("_count", "").str.title()
    else:
        valid_modalities = {"Cardinal", "Fixed", "Mutable"}
        for val in df["dominant_modality"]:
            if val not in valid_modalities:
                raise ValueError(f"Invalid dominant_modality '{val}'. Expected one of {valid_modalities}")

    # 5. Restore relational aspect matches if missing or null
    if "sun_moon_same_element" not in df.columns or df["sun_moon_same_element"].isnull().any():
        df["sun_moon_same_element"] = (
            df.apply(lambda r: get_element(str(r["sun_sign"])), axis=1)
            == df.apply(lambda r: get_element(str(r["moon_sign"])), axis=1)
        ).astype(int)
    else:
        df["sun_moon_same_element"] = pd.to_numeric(df["sun_moon_same_element"], errors="coerce").fillna(0).astype(int)

    if "venus_mars_same_element" not in df.columns or df["venus_mars_same_element"].isnull().any():
        df["venus_mars_same_element"] = (
            df.apply(lambda r: get_element(str(r["venus_sign"])), axis=1)
            == df.apply(lambda r: get_element(str(r["mars_sign"])), axis=1)
        ).astype(int)
    else:
        df["venus_mars_same_element"] = pd.to_numeric(df["venus_mars_same_element"], errors="coerce").fillna(0).astype(int)

    # 6. House numbers default to 1 if not provided
    house_cols = ["sun_house", "moon_house", "venus_house", "mars_house", "jupiter_house", "saturn_house"]
    for col in house_cols:
        if col not in df.columns or df[col].isnull().any():
            df[col] = 1
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(1).astype(int)

    # Verify all expected columns are present
    expected_cols = CATEGORICAL_FEATURE_COLS + NUMERICAL_FEATURE_COLS
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Feature schema validation failed before inference: Missing columns {missing}. "
            f"Expected schema: {expected_cols}. Actual: {list(df.columns)}"
        )

    return df[expected_cols]
