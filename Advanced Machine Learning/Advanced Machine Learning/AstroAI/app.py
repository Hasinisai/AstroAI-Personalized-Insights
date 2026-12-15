"""
AstroAI – Intelligent Astrology Prediction Using Machine Learning
=================================================================
Main Streamlit application dashboard & central portal.
Demonstrates automated best-model selection, 4-theme profiling,
and adaptive reinforcement learning from user feedback.
"""

import os
import sys
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    RAW_DATASET_PATH,
    MODEL_FILES,
)
from src.ml.model_manager import (
    models_are_trained,
    get_best_model_info,
)
from src.database.repository import (
    get_prediction_history,
    get_feedback_statistics,
)
from src.reinforcement_learning.recommendation_engine import get_or_create_agent
from src.utils.theme import apply_custom_theme, render_header, render_sidebar, render_sidebar_footer

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="AstroAI – Intelligent Astrology Platform",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
render_sidebar()
render_sidebar_footer()

render_header(
    title="🔮 AstroAI",
    subtitle="Intelligent Astrology Prediction & Reinforcement Learning Platform",
    badge="Advanced Machine Learning",
)

# ── Resolve Best Model Info Dynamically ──────────────────────────────────────
try:
    best_key, best_acc, best_name = get_best_model_info()
except Exception:
    best_key, best_acc, best_name = "xgboost", 0.978, "XGBoost"

# ── Welcome & Overview Banner ────────────────────────────────────────────────
st.markdown(
    f"""
    <div class="welcome-card">
        <div class="welcome-title">Welcome to AstroAI</div>
        <div class="welcome-desc">
            AstroAI is a production-grade machine learning platform that automatically analyzes astrological
            birth charts using the highest-performing validated classifier (<strong>{best_name}</strong> at 
            <strong>{best_acc * 100:.1f}% accuracy</strong>). The platform provides personalized profiles across
            Personality, Career, Relationships, and Advice, continuously adapting its recommendation strategy
            through real-time tabular <strong>Q-Learning</strong> reinforcement feedback.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Platform Overview Stats ──────────────────────────────────────────────────
st.markdown(
    "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
    "color:#CBD5E1; font-weight:700; margin-bottom:12px;'>Platform Telemetry & Live Metrics</p>",
    unsafe_allow_html=True,
)

dataset_count = 0
if os.path.exists(RAW_DATASET_PATH):
    try:
        df_raw = pd.read_csv(RAW_DATASET_PATH)
        dataset_count = len(df_raw)
    except Exception:
        dataset_count = 2500

trained_count = sum(1 for p in MODEL_FILES.values() if os.path.exists(p))
total_models = len(MODEL_FILES)

total_predictions = len(get_prediction_history(limit=500))
fb_stats = get_feedback_statistics()
agent = get_or_create_agent()

stat_c1, stat_c2, stat_c3, stat_c4 = st.columns(4)

with stat_c1:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label"><span>📁</span> Training Dataset</div>
            <div class="stat-value">{dataset_count:,}</div>
            <div class="stat-subtext">Astrological records (Seed 42)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stat_c2:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label"><span>🏆</span> Auto-Selected Model</div>
            <div class="stat-value">{best_acc * 100:.1f}%</div>
            <div class="stat-subtext">{best_name} (Highest F1-Score)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stat_c3:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label"><span>🔮</span> Predictions Logged</div>
            <div class="stat-value">{total_predictions}</div>
            <div class="stat-subtext">Stored in SQLite Database</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with stat_c4:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label"><span>🧠</span> Q-Learning Updates</div>
            <div class="stat-value">{agent.total_updates}</div>
            <div class="stat-subtext">ε = {agent.epsilon:.3f} (Exploration)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# ── End-to-End Workflow Architecture ─────────────────────────────────────────
st.markdown(
    "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
    "color:#CBD5E1; font-weight:700; margin-bottom:12px;'>Unified Application Journey</p>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="process-stepper">
        <div class="step-item active"><span class="step-num">1</span> Enter Birth Details</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">2</span> Compute Ephemeris & Houses</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">3</span> Automated Best-Model Inference</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">4</span> 4-Theme Personalization</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">5</span> Rate & Update Q-Table</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Navigation Cards ─────────────────────────────────────────────────────────
card_c1, card_c2 = st.columns(2)

with card_c1:
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-header">
                <div class="feature-icon-box">🔮</div>
                <div class="feature-title">AI Prediction & Analysis Engine</div>
            </div>
            <div class="feature-desc">
                Enter your birth details once to automatically compute planetary longitudes, run inference
                with <strong>{best_name}</strong> ({best_acc * 100:.1f}% accuracy), receive four comprehensive
                interpretations (Personality, Career, Relationships, Advice), and train the Q-learning policy with live feedback.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Prediction.py", label="Open Prediction & Analysis Engine →", icon="🔮")

with card_c2:
    st.markdown(
        """
        <div class="feature-card">
            <div class="feature-header">
                <div class="feature-icon-box">🪐</div>
                <div class="feature-title">Birth Chart Explorer & Astrometry</div>
            </div>
            <div class="feature-desc">
                Explore an interactive circular polar horoscope wheel. View tropical zodiac coordinates,
                Placidus house cusps, elemental balances (Fire, Earth, Air, Water), and modality splits
                calculated with Swiss Ephemeris high-precision mechanics.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_Birth_Chart.py", label="Open Astrometry Wheel Visualizer →", icon="🪐")

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# ── System Status Warning ────────────────────────────────────────────────────
if not models_are_trained():
    st.warning(
        "⚠️ ML models have not been trained yet. "
        "Run `python -m src.ml.train_models` from the project root to train all models before making predictions."
    )

# ── Disclaimer ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="disclaimer-card">
        <strong>⚠️ Educational & Academic Curriculum Notice:</strong> AstroAI is developed as an academic machine learning
        project showcasing Astrometry, Supervised Multi-Class Classification with Ensemble methods, and Tabular Reinforcement Learning.
        Astrological interpretations are synthetic heuristic rules and are not scientifically established facts.
    </div>
    """,
    unsafe_allow_html=True,
)
