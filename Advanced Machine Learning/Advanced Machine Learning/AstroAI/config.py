"""
AstroAI Configuration
=====================
Central configuration for the AstroAI application.
All paths, hyperparameters, and settings are defined here.
"""

import os

# ── Project Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATABASE_PATH = os.path.join(PROJECT_ROOT, "astroai.db")

# Dataset files
RAW_DATASET_PATH = os.path.join(DATA_DIR, "astrology_dataset.csv")
PROCESSED_DATASET_PATH = os.path.join(DATA_DIR, "processed_dataset.csv")

# Model files
MODEL_FILES = {
    "random_forest": os.path.join(MODELS_DIR, "random_forest.pkl"),
    "adaboost": os.path.join(MODELS_DIR, "adaboost.pkl"),
    "gradient_boosting": os.path.join(MODELS_DIR, "gradient_boosting.pkl"),
    "xgboost": os.path.join(MODELS_DIR, "xgboost.pkl"),
    "neural_network": os.path.join(MODELS_DIR, "neural_network.keras"),
}
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
ONEHOT_ENCODER_PATH = os.path.join(MODELS_DIR, "onehot_encoder.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
Q_LEARNING_AGENT_PATH = os.path.join(MODELS_DIR, "q_learning_agent.pkl")
MODEL_RESULTS_PATH = os.path.join(MODELS_DIR, "model_results.json")

# ── Dataset Generation ─────────────────────────────────────────────────────
DATASET_SIZE = 2500  # Number of synthetic samples to generate
RANDOM_SEED = 42
TEST_SIZE = 0.2

# ── Zodiac System ──────────────────────────────────────────────────────────
ZODIAC_SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]

ELEMENTS = {
    "Fire": ["Aries", "Leo", "Sagittarius"],
    "Earth": ["Taurus", "Virgo", "Capricorn"],
    "Air": ["Gemini", "Libra", "Aquarius"],
    "Water": ["Cancer", "Scorpio", "Pisces"]
}

MODALITIES = {
    "Cardinal": ["Aries", "Cancer", "Libra", "Capricorn"],
    "Fixed": ["Taurus", "Leo", "Scorpio", "Aquarius"],
    "Mutable": ["Gemini", "Virgo", "Sagittarius", "Pisces"]
}

PLANETS = [
    "Sun", "Moon", "Mercury", "Venus", "Mars",
    "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"
]

HOUSES = list(range(1, 13))  # Houses 1-12

# ── Interpretation Categories ──────────────────────────────────────────────
INTERPRETATION_CATEGORIES = ["Personality", "Career", "Relationships", "General"]

# ── Model Hyperparameters ──────────────────────────────────────────────────
RANDOM_FOREST_PARAMS = {
    "n_estimators": 150,
    "max_depth": 12,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

ADABOOST_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "random_state": RANDOM_SEED,
}

GRADIENT_BOOSTING_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "max_depth": 5,
    "min_samples_split": 5,
    "subsample": 0.8,
    "random_state": RANDOM_SEED,
}

XGBOOST_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "eval_metric": "mlogloss",
    "verbosity": 0,
}

NEURAL_NETWORK_PARAMS = {
    "hidden_layers": [128, 64, 32],
    "dropout_rate": 0.3,
    "learning_rate": 0.001,
    "epochs": 100,
    "batch_size": 32,
    "patience": 10,  # Early stopping patience
}

# ── Q-Learning Hyperparameters ─────────────────────────────────────────────
Q_LEARNING_PARAMS = {
    "learning_rate": 0.1,       # alpha – how much new info overrides old
    "discount_factor": 0.9,     # gamma – importance of future rewards
    "epsilon": 0.2,             # exploration rate
    "epsilon_decay": 0.995,     # decay exploration over time
    "epsilon_min": 0.05,        # minimum exploration
    "num_episodes": 500,        # training episodes for pre-training
}

# ── Recommendation Actions ─────────────────────────────────────────────────
RECOMMENDATION_ACTIONS = [
    "Personality interpretation",
    "Career interpretation",
    "Relationship interpretation",
    "General interpretation",
    "Educational astrology explanation",
]

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
