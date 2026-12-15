"""
Dataset Generator
=================
Generates a reproducible synthetic astrology dataset with deterministic,
rule-based labeling so that the classification task has learnable patterns.

IMPORTANT DISCLAIMER
--------------------
This dataset is **entirely synthetic**.  The labeling rules are simplified
educational heuristics – they do NOT reflect real-world scientific evidence
about astrology or personality.  The purpose is to demonstrate machine-
learning classification on structured categorical data.

Run directly:
    python -m src.data.dataset_generator
"""

import os
import sys
import numpy as np
import pandas as pd

# Allow running as  python -m src.data.dataset_generator
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import (
    ZODIAC_SIGNS,
    ELEMENTS,
    MODALITIES,
    HOUSES,
    INTERPRETATION_CATEGORIES,
    DATASET_SIZE,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    DATA_DIR,
)


def _sign_to_element(sign: str) -> str:
    for elem, signs in ELEMENTS.items():
        if sign in signs:
            return elem
    return "Unknown"


def _sign_to_modality(sign: str) -> str:
    for mod, signs in MODALITIES.items():
        if sign in signs:
            return mod
    return "Unknown"


def _element_counts(row: pd.Series, sign_cols: list) -> dict:
    """Count how many of the given sign columns fall in each element."""
    counts = {"Fire": 0, "Earth": 0, "Air": 0, "Water": 0}
    for col in sign_cols:
        elem = _sign_to_element(row[col])
        if elem in counts:
            counts[elem] += 1
    return counts


def _modality_counts(row: pd.Series, sign_cols: list) -> dict:
    counts = {"Cardinal": 0, "Fixed": 0, "Mutable": 0}
    for col in sign_cols:
        mod = _sign_to_modality(row[col])
        if mod in counts:
            counts[mod] += 1
    return counts


def _assign_label(row: pd.Series) -> str:
    """
    Deterministic rule-based labeling.

    Rules (checked in order – first match wins):
    1. **Personality** – dominant Fire/Water element AND Cardinal/Fixed modality
       AND Sun in [Aries, Leo, Scorpio, Cancer, Pisces].
    2. **Career** – dominant Earth element OR Saturn in houses 2,6,10
       OR Mars in Fire sign.
    3. **Relationships** – Venus in Water/Air sign AND Moon in houses 4,5,7,8.
    4. **General** – everything else.

    These rules are deliberately simplified so the ML models can discover
    the patterns while still leaving a realistic amount of overlap / noise.
    """
    sun_sign = row["sun_sign"]
    moon_sign = row["moon_sign"]
    venus_sign = row["venus_sign"]
    mars_sign = row["mars_sign"]
    saturn_sign = row["saturn_sign"]

    sun_house = row["sun_house"]
    moon_house = row["moon_house"]
    venus_house = row["venus_house"]
    mars_house = row["mars_house"]
    saturn_house = row.get("saturn_house", 1)

    fire_count = row["fire_count"]
    earth_count = row["earth_count"]
    water_count = row["water_count"]
    air_count = row["air_count"]

    cardinal = row["cardinal_count"]
    fixed = row["fixed_count"]
    mutable = row["mutable_count"]

    # Rule 1 – Personality
    personality_signs = {"Aries", "Leo", "Scorpio", "Cancer", "Pisces", "Aquarius"}
    if (
        sun_sign in personality_signs
        and (fire_count >= 3 or water_count >= 3)
        and (cardinal >= 3 or fixed >= 3)
    ):
        return "Personality"

    # Rule 2 – Career
    if (
        earth_count >= 3
        or saturn_house in (2, 6, 10)
        or (_sign_to_element(mars_sign) == "Fire" and mars_house in (1, 6, 10))
    ):
        return "Career"

    # Rule 3 – Relationships
    venus_elem = _sign_to_element(venus_sign)
    if (
        venus_elem in ("Water", "Air")
        and moon_house in (4, 5, 7, 8)
    ):
        return "Relationships"

    # Rule 4 – General (default)
    return "General"


def generate_dataset(
    n_samples: int = DATASET_SIZE,
    seed: int = RANDOM_SEED,
    save_path: str = RAW_DATASET_PATH,
) -> pd.DataFrame:
    """
    Generate and save a reproducible synthetic astrology dataset.

    Parameters
    ----------
    n_samples : number of rows to generate
    seed      : random seed for full reproducibility
    save_path : CSV output path

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.RandomState(seed)

    sign_cols = [
        "sun_sign", "moon_sign", "ascendant_sign",
        "mercury_sign", "venus_sign", "mars_sign",
        "jupiter_sign", "saturn_sign",
    ]
    house_cols = [
        "sun_house", "moon_house", "venus_house",
        "mars_house", "jupiter_house", "saturn_house",
    ]

    data = {}

    # Random zodiac signs for each planet
    for col in sign_cols:
        data[col] = rng.choice(ZODIAC_SIGNS, size=n_samples)

    # Random house placements (1-12)
    for col in house_cols:
        data[col] = rng.choice(HOUSES, size=n_samples)

    df = pd.DataFrame(data)

    # Compute element counts
    for elem in ["Fire", "Earth", "Air", "Water"]:
        col_name = f"{elem.lower()}_count"
        df[col_name] = df.apply(
            lambda row: sum(
                1 for c in sign_cols if _sign_to_element(row[c]) == elem
            ),
            axis=1,
        )

    # Compute modality counts
    for mod in ["Cardinal", "Fixed", "Mutable"]:
        col_name = f"{mod.lower()}_count"
        df[col_name] = df.apply(
            lambda row: sum(
                1 for c in sign_cols if _sign_to_modality(row[c]) == mod
            ),
            axis=1,
        )

    # Planetary relationship features
    df["sun_moon_same_element"] = (
        df.apply(lambda r: _sign_to_element(r["sun_sign"]), axis=1)
        == df.apply(lambda r: _sign_to_element(r["moon_sign"]), axis=1)
    ).astype(int)

    df["venus_mars_same_element"] = (
        df.apply(lambda r: _sign_to_element(r["venus_sign"]), axis=1)
        == df.apply(lambda r: _sign_to_element(r["mars_sign"]), axis=1)
    ).astype(int)

    # Dominant element & modality as features
    elem_cols = ["fire_count", "earth_count", "air_count", "water_count"]
    df["dominant_element"] = df[elem_cols].idxmax(axis=1).str.replace("_count", "").str.title()

    mod_cols = ["cardinal_count", "fixed_count", "mutable_count"]
    df["dominant_modality"] = df[mod_cols].idxmax(axis=1).str.replace("_count", "").str.title()

    # ── Assign labels using deterministic rules ────────────────────────
    df["interpretation_category"] = df.apply(_assign_label, axis=1)

    # ── Generate interpretation text templates ─────────────────────────
    df["interpretation_text"] = df.apply(
        lambda r: _make_interpretation_text(r), axis=1
    )

    # Ensure output directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[OK] Dataset generated: {n_samples} samples -> {save_path}")
    print(f"   Class distribution:\n{df['interpretation_category'].value_counts().to_string()}")
    return df


def _make_interpretation_text(row: pd.Series) -> str:
    """Create a short template-based interpretation sentence."""
    cat = row["interpretation_category"]
    sun = row["sun_sign"]
    moon = row["moon_sign"]

    if cat == "Personality":
        return (
            f"As a {sun} Sun with a {moon} Moon, your personality blends "
            f"the qualities of {_sign_to_element(sun)} and {_sign_to_element(moon)}."
        )
    elif cat == "Career":
        return (
            f"Your {sun} Sun and emphasis on {_sign_to_element(row['saturn_sign'])} "
            f"Saturn suggest a career that values discipline and tangible results."
        )
    elif cat == "Relationships":
        return (
            f"With Venus in {row['venus_sign']} and Moon in house {row['moon_house']}, "
            f"you seek emotional depth and intellectual connection in relationships."
        )
    else:
        return (
            f"Your chart's dominant {row['dominant_element']} element and "
            f"{row['dominant_modality']} modality paint a broad picture of "
            f"adaptability and resilience."
        )


# ── CLI entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print("=" * 60)
    print("  AstroAI - Synthetic Dataset Generator")
    print("=" * 60)
    print(f"  Samples   : {DATASET_SIZE}")
    print(f"  Seed      : {RANDOM_SEED}")
    print(f"  Output    : {RAW_DATASET_PATH}")
    print()
    df = generate_dataset()
    print()
    print("Sample rows:")
    print(df.head(3).to_string())
    print()
    print("Done.")
