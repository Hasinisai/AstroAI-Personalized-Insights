# 🔮 AstroAI: Intelligent Astrology Prediction Using Machine Learning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)

A complete, end-to-end Machine Learning application demonstrating predictive modeling, birth chart astrometry, ensemble learning, and multi-dimensional astrological profile synthesis.

---

## ⚠️ Academic & Entertainment Disclaimer

> **Important Notice:** Astrology interpretations and planetary readings in AstroAI are synthetic, rule-based heuristics developed solely for academic demonstration, computer science curriculum requirements, and entertainment. They do not constitute scientifically verified claims, nor should they be used for real-world personal or medical decision-making.

---

## 📌 Project Architecture & Core Syllabus Concepts

AstroAI is designed as an interactive showcase of foundational and advanced Machine Learning concepts:

1. **Astrological Birth Chart Engine:**
   - Tropical Zodiac with Placidus / Equal house division.
   - Computes longitudes of Sun, Moon, Mercury, Venus, Mars, Jupiter, Saturn, Uranus, Neptune, and Pluto.
   - Hybrid Swiss Ephemeris (`pyswisseph`) integration with an analytical Keplerian astronomical fallback engine (100% offline standalone compatibility).
2. **Supervised Multi-Class Classification:**
   - Classifies birth chart configurations into 4 interpretation archetypes: **Personality**, **Career**, **Relationships**, and **General**.
   - Compares industry-standard algorithms:
     - **Random Forest Classifier** (Bagging Ensemble)
     - **AdaBoost Classifier** (Adaptive Boosting using SAMME)
     - **Gradient Boosting Classifier** (Sequential Residual Learning)
     - **XGBoost Classifier** (Regularized Gradient Boosting with 2nd-order Taylor expansions)
     - **TensorFlow / Keras Neural Network** (Multi-Layer Perceptron with Batch Normalization and Dropout)
3. **Model Performance Evaluation:**
   - Multi-class Accuracy, Precision (Macro), Recall (Macro), F1-Score (Macro).
   - Class probabilities, confidence metrics, and comparative evaluation metrics.
4. **Four-Section Interpretation Synthesis:**
   - **Personality Analysis**: Core strengths, challenges, and personal growth grounded in Sun/Moon signs and elemental distribution.
   - **Career Guidance**: Professional work-style, exploratory career fields, and targeted skill development derived from Mars, Saturn, Mercury, and Jupiter placements.
   - **Relationship Analysis**: Emotional communication styles, relationship tendencies, and healthy interpersonal suggestions based on Moon, Venus, and Mars positions.
   - **Personalized Advice**: Actionable next steps synthesized across all three life themes, guided by ML prediction confidence.
5. **Persistence Layer (SQLite Database):**
   - Stores user profiles, prediction outputs, probability vectors, and chart summaries.

---

## 📂 Repository File Structure

```
AstroAI/
├── app.py                          # Streamlit application dashboard & entry point
├── config.py                       # Global configuration, hyperparameters, & file paths
├── requirements.txt                # Python package dependencies
├── README.md                       # Comprehensive documentation & reference guide
├── pytest.ini                      # Pytest plugin configuration
├── astroai.db                      # Local SQLite database
├── data/
│   ├── astrology_dataset.csv       # Raw synthetic dataset (2,500 samples)
│   └── processed_dataset.csv       # Preprocessed dataset
├── models/
│   ├── random_forest.pkl           # Trained Random Forest model
│   ├── adaboost.pkl                # Trained AdaBoost model
│   ├── gradient_boosting.pkl       # Trained Gradient Boosting model
│   ├── xgboost.pkl                 # Trained XGBoost model
│   ├── neural_network.keras        # Trained TensorFlow/Keras Neural Network
│   ├── label_encoder.pkl           # Target LabelEncoder
│   ├── scaler.pkl                  # Feature StandardScaler
│   ├── onehot_encoder.pkl          # Categorical OneHotEncoder
│   ├── feature_names.pkl           # Enriched feature names list
│   └── model_results.json          # Metrics & confusion matrices comparison
├── pages/
│   ├── 1_Birth_Chart.py            # Page 1: Planetary positions & polar chart
│   └── 2_Prediction.py             # Page 2: ML inference & four-section analysis
├── src/
│   ├── __init__.py
│   ├── astrology/
│   │   ├── __init__.py
│   │   ├── birth_chart.py          # Birth chart generator & geocoding
│   │   ├── planetary_positions.py  # Swiss Ephemeris & Keplerian fallback calculations
│   │   ├── zodiac.py               # Tropical zodiac boundaries, elements, modalities
│   │   └── interpretation.py       # Deterministic four-section interpretation generator
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset_generator.py    # Synthetic dataset generator
│   │   ├── preprocessing.py        # Pipelines: OneHotEncoding, Scaling, Train/Test split
│   │   └── validation.py           # Input sanitization and feature schema validators
│   ├── database/
│   │   ├── __init__.py
│   │   ├── database.py             # SQLite DDL schema and connection manager
│   │   ├── models.py               # Table schema definitions
│   │   └── repository.py           # Repository layer wrappers
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── evaluate.py             # Accuracy, precision, recall, F1, confusion matrix
│   │   ├── model_manager.py        # Model loading & availability checks
│   │   ├── neural_network.py       # Keras Sequential model architecture
│   │   ├── predict.py              # Unified inference pipeline
│   │   └── train_models.py         # Batch training script for models
│   └── utils/
│       ├── __init__.py
│       ├── helpers.py              # Formatting & logging utilities
│       └── theme.py                # High-contrast UI theme & styling system
└── tests/
    ├── __init__.py
    ├── test_astrology.py           # Unit tests for zodiac & birth chart engine
    ├── test_data_and_preprocessing.py # Unit tests for data generation, schema, & encoders
    ├── test_database.py            # Unit tests for SQLite persistence & queries
    ├── test_interpretations.py     # Unit tests for four interpretation sections & determinism
    ├── test_ml_and_pipeline.py     # Integration tests for ML inference & evaluation
    └── test_q_learning.py          # Unit tests for reinforcement learning components
```

---

## ⚡ Quick Start & Installation Guide

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 installed.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset
Create the synthetic dataset of 2,500 samples:
```bash
python -m src.data.dataset_generator
```

### 4. Train All Machine Learning Models
Train Random Forest, AdaBoost, Gradient Boosting, and XGBoost:
```bash
python -m src.ml.train_models
```

### 5. Run Automated Tests
Execute the unit and integration test suite:
```bash
python -m pytest tests/ -v
```

### 6. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Viva / Oral Exam Quick Reference

| Question | Short Answer |
|---|---|
| **What is Ensemble Learning?** | A technique combining predictions from multiple base models to produce a single stronger predictor with lower variance or bias. |
| **Bagging vs Boosting?** | *Bagging* (e.g. Random Forest) trains models independently in parallel on bootstrap samples to reduce variance. *Boosting* (e.g. AdaBoost, XGBoost) trains models sequentially, where each model corrects errors of its predecessor to reduce bias. |
| **How does feature encoding work here?** | Categorical planetary and modality features are encoded via `OneHotEncoder`, while continuous house placements and element counts are normalized using `StandardScaler` fitted strictly on training data to avoid data leakage. |
| **How are the four interpretation sections generated?** | The four sections (Personality, Career, Relationships, Advice) are generated deterministically from calculated celestial coordinates (Sun, Moon, Mars, Venus, Saturn, Jupiter) and enriched with ML classification confidence. |
| **Why use both Swiss Ephemeris and Keplerian fallback?** | Swiss Ephemeris delivers high precision astrometric positions, while the pure-Python Keplerian fallback ensures the application runs autonomously on systems without C++ build tools. |

---

## 📜 License & Acknowledgments
Built for Advanced Machine Learning academic coursework. Open-source educational software.
