"""
Tests for Automatic Best-Model Selection and Q-Learning Feedback Integration
=============================================================================
Verifies:
  1. The best model is dynamically selected from evaluation results (XGBoost).
  2. The inference pipeline automatically runs the best model without user input.
  3. No model-selection dropdown exists in the user-facing prediction UI.
  4. User feedback maps to correct rewards (+1, 0, -1) and performs Bellman Q-updates.
  5. Updated Q-values and agent state persist to disk and database.
  6. Duplicate feedback submissions for the same prediction are prevented.
  7. Feedback statistics are correctly aggregated for the transparency dashboard.
"""

import os
import sys
import uuid
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ml.model_manager import (
    get_best_model,
    get_best_model_accuracy,
    get_best_model_display_name,
    get_best_model_info,
    load_best_model,
    models_are_trained,
)
from src.ml.predict import predict, predict_best_model
from src.reinforcement_learning.recommendation_engine import (
    get_or_create_agent,
    get_recommendation,
    process_user_feedback,
    FEEDBACK_REWARD_MAP,
)
from src.database.repository import (
    save_prediction,
    create_or_get_user,
    has_feedback_for_prediction,
    get_feedback_statistics,
    get_prediction_by_id,
)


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


# ── 1. Automatic Best-Model Selection Tests ──────────────────────────────────

def test_models_are_trained():
    assert models_are_trained() is True


def test_get_best_model_identifies_xgboost():
    key, acc, name = get_best_model_info()
    assert key == "xgboost"
    assert acc == pytest.approx(0.978, rel=1e-2)
    assert name == "XGBoost"
    assert get_best_model() == "xgboost"
    assert get_best_model_accuracy() == pytest.approx(0.978, rel=1e-2)
    assert get_best_model_display_name() == "XGBoost"


def test_load_best_model():
    model = load_best_model()
    assert model is not None
    # Check that it's an XGBoost classifier
    model_type = type(model).__name__.lower()
    assert "xgb" in model_type or hasattr(model, "get_booster")


def test_predict_automatic_best_model(sample_chart):
    # Predict without passing any model name — must automatically use XGBoost
    res = predict(sample_dict=sample_chart)
    assert res["model_used"] == "xgboost"
    assert res["model_display_name"] == "XGBoost"
    assert res["model_accuracy"] == pytest.approx(0.978, rel=1e-2)
    assert res["predicted_category"] in ["Personality", "Career", "Relationships", "General"]
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["probabilities"]) == 4


def test_predict_best_model_convenience(sample_chart):
    res = predict_best_model(sample_chart)
    assert res["model_used"] == "xgboost"
    assert "predicted_category" in res


def test_prediction_page_has_no_model_selection_dropdown():
    page_path = os.path.join(os.path.dirname(__file__), "..", "pages", "2_Prediction.py")
    with open(page_path, "r", encoding="utf-8") as f:
        code = f.read()

    # The user must not be offered a dropdown to select ML models
    assert "selected_model = st.selectbox" not in code
    assert "Select Machine Learning Model" not in code
    assert 'st.selectbox("Algorithm for Model Inference' not in code


# ── 2. Q-Learning Feedback & Reward Processing Tests ─────────────────────────

def test_feedback_reward_mapping():
    assert FEEDBACK_REWARD_MAP["Helpful"] == 1.0
    assert FEEDBACK_REWARD_MAP["Neutral"] == 0.0
    assert FEEDBACK_REWARD_MAP["Not Helpful"] == -1.0


def test_process_user_feedback_positive_reward(sample_chart):
    # Create test prediction record
    uid = create_or_get_user(display_name="Test User RL")
    pred_res = predict_best_model(sample_chart)
    pred_id = save_prediction(
        user_id=uid,
        model_name=pred_res["model_used"],
        predicted_category=pred_res["predicted_category"],
        probabilities=pred_res["probabilities"],
        chart_summary="Sun: Leo, Moon: Aries",
        model_accuracy=0.978,
        recommended_action="Career interpretation",
    )

    rec = get_recommendation(pred_res["predicted_category"], chart_data=sample_chart)
    state = rec["state"]
    action_idx = rec["action_idx"]

    # Submit helpful feedback (+1)
    res = process_user_feedback(
        prediction_id=pred_id,
        feedback_label="Helpful",
        improvement_notes="Great insight!",
        state=state,
        action_idx=action_idx,
        recommended_action=rec["action_name"],
    )

    assert res["status"] == "success"
    assert res["reward"] == 1.0
    assert "old_q_value" in res
    assert "new_q_value" in res
    assert res["total_updates"] > 0
    assert has_feedback_for_prediction(pred_id) is True


def test_duplicate_feedback_prevention(sample_chart):
    uid = create_or_get_user(display_name="Duplicate Test User")
    pred_res = predict_best_model(sample_chart)
    pred_id = save_prediction(
        user_id=uid,
        model_name="xgboost",
        predicted_category="Personality",
        probabilities=pred_res["probabilities"],
    )

    # First submission
    res1 = process_user_feedback(
        prediction_id=pred_id,
        feedback_label="Helpful",
        improvement_notes="First",
    )
    assert res1["status"] == "success"

    # Second submission with same prediction_id must be rejected
    res2 = process_user_feedback(
        prediction_id=pred_id,
        feedback_label="Not Helpful",
        improvement_notes="Duplicate attempt",
    )
    assert res2["status"] == "already_submitted"


def test_q_learning_persistence():
    agent1 = get_or_create_agent()
    init_updates = agent1.total_updates

    state = (1, 1, 1)
    action = 1
    old_q = float(agent1.q_table[state][action])
    agent1.update(state, action, reward=1.0, next_state=(1, 1, 2))
    agent1.save()

    # Reload from disk in a fresh agent instance
    agent2 = get_or_create_agent()
    new_q = float(agent2.q_table[state][action])

    assert agent2.total_updates == init_updates + 1
    assert new_q > old_q


def test_feedback_statistics_aggregation():
    stats = get_feedback_statistics()
    assert "total_feedback" in stats
    assert "helpful_count" in stats
    assert "neutral_count" in stats
    assert "not_helpful_count" in stats
    assert stats["total_feedback"] >= 0

