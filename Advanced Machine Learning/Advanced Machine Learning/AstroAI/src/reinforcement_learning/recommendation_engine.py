"""
Recommendation Engine
=====================
High-level interface between the tabular Q-learning agent, the ML prediction
pipeline, and the Streamlit UI.

Provides:
- Selection of personalized presentation recommendations based on Q-values.
- Processing and persistence of user feedback ratings into Bellman Q-table updates.
- Feedback validation and prevention of duplicate submissions.
"""

import os
import sys
from typing import Optional, Dict, Any, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from config import (
    Q_LEARNING_AGENT_PATH,
    RECOMMENDATION_ACTIONS,
    INTERPRETATION_CATEGORIES,
)
from src.reinforcement_learning.q_learning import QLearningAgent
from src.astrology.interpretation import generate_interpretation
from src.database.repository import (
    save_feedback,
    has_feedback_for_prediction,
    get_prediction_by_id,
    save_q_values,
)


# Mapping from user-facing feedback label to numerical reinforcement reward
FEEDBACK_REWARD_MAP = {
    "Helpful": 1.0,
    "Neutral": 0.0,
    "Not Helpful": -1.0,
}


def get_or_create_agent() -> QLearningAgent:
    """Load existing agent or create + pretrain a new one with persistence."""
    try:
        agent = QLearningAgent.load()
    except Exception:
        agent = QLearningAgent()
        agent.pretrain()
        agent.save()
    return agent


def get_recommendation(
    predicted_category: str,
    user_preference: Optional[str] = None,
    last_feedback: int = 0,
    chart_data: Optional[dict] = None,
) -> dict:
    """
    Select a personalized recommendation action using the ε-greedy Q-learning policy.

    Parameters
    ----------
    predicted_category : Primary category predicted by the supervised ML model
    user_preference    : Optional user preference (defaults to predicted_category)
    last_feedback      : Last feedback reward (-1, 0, or +1)
    chart_data         : Birth chart feature dictionary

    Returns
    -------
    dict containing:
        action_idx, action_name, state, state_key, q_value, epsilon, total_updates, interpretation_text
    """
    agent = get_or_create_agent()
    pref = user_preference or predicted_category or "Personality"

    state = agent.encode_state(predicted_category, pref, last_feedback)
    action_idx = agent.select_action(state)
    action_name = agent.action_name(action_idx)
    current_q = float(agent.q_table[state][action_idx])

    if action_idx < len(INTERPRETATION_CATEGORIES):
        category = INTERPRETATION_CATEGORIES[action_idx]
    else:
        category = "General"

    if chart_data:
        interpretation = generate_interpretation(category, chart_data)
    else:
        interpretation = (
            f"Based on current Q-learning policy, the system highlights: {action_name}."
        )

    return {
        "action_idx": action_idx,
        "action_name": action_name,
        "interpretation_text": interpretation,
        "state": state,
        "state_key": str(state),
        "q_value": round(current_q, 4),
        "epsilon": round(float(agent.epsilon), 4),
        "total_updates": int(agent.total_updates),
    }


def process_user_feedback(
    prediction_id: str,
    feedback_label: str,
    improvement_notes: str = "",
    state: Optional[Tuple[int, int, int]] = None,
    action_idx: Optional[int] = None,
    recommended_action: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Process user feedback, apply Bellman Q-learning update, persist updated agent,
    and save feedback record to the database. Prevents duplicate submissions.

    Parameters
    ----------
    prediction_id     : ID of the associated prediction record
    feedback_label    : 'Helpful', 'Neutral', or 'Not Helpful'
    improvement_notes : Optional user textual comment
    state             : Q-learning state tuple (cat_idx, pref_idx, fb_idx)
    action_idx        : Action index that was recommended
    recommended_action: String description of recommended action

    Returns
    -------
    dict with status, reward, old_q, new_q, delta_q, total_updates, epsilon
    """
    if has_feedback_for_prediction(prediction_id):
        return {
            "status": "already_submitted",
            "message": "Feedback for this prediction has already been recorded.",
        }

    if feedback_label not in FEEDBACK_REWARD_MAP:
        raise ValueError(f"Invalid feedback label: '{feedback_label}'. Expected one of {list(FEEDBACK_REWARD_MAP.keys())}")

    reward = FEEDBACK_REWARD_MAP[feedback_label]

    # Reconstruct state and action if not supplied directly
    pred_record = get_prediction_by_id(prediction_id) if prediction_id else None
    pred_cat = pred_record.get("predicted_category", "Personality") if pred_record else "Personality"

    agent = get_or_create_agent()

    if state is None:
        state = agent.encode_state(pred_cat, pred_cat, 0)

    if action_idx is None:
        # Match from recommended action name or default to predicted category index
        action_idx = agent._category_to_idx(pred_cat)

    action_name = recommended_action or agent.action_name(action_idx)

    # Next state transition: reflect the feedback reward received
    next_state = agent.encode_state(pred_cat, pred_cat, int(reward))

    # Apply Bellman Q-update
    old_q = float(agent.q_table[state][action_idx])
    agent.update(state, action_idx, reward, next_state)
    new_q = float(agent.q_table[state][action_idx])

    # Persist updated agent to disk
    agent.save()

    # Persist Q-value and feedback record to database
    state_key_str = str(state)
    save_q_values(state_key_str, action_idx, new_q)

    fb_id = save_feedback(
        prediction_id=prediction_id,
        recommendation=action_name,
        feedback_value=feedback_label,
        reward=reward,
        improvement_notes=improvement_notes,
        state_key=state_key_str,
        action_idx=action_idx,
        old_q_value=round(old_q, 4),
        new_q_value=round(new_q, 4),
    )

    return {
        "status": "success",
        "feedback_id": fb_id,
        "reward": reward,
        "old_q_value": round(old_q, 4),
        "new_q_value": round(new_q, 4),
        "delta_q": round(new_q - old_q, 4),
        "total_updates": int(agent.total_updates),
        "epsilon": round(float(agent.epsilon), 4),
    }


def submit_feedback(
    state: tuple,
    action_idx: int,
    reward: float,
    next_predicted_category: str = None,
    next_user_preference: str = None,
) -> dict:
    """
    Legacy API for backward compatibility with existing tests.
    """
    agent = get_or_create_agent()

    next_cat = next_predicted_category or INTERPRETATION_CATEGORIES[state[0]]
    next_pref = next_user_preference or INTERPRETATION_CATEGORIES[state[1]]
    next_state = agent.encode_state(next_cat, next_pref, int(reward))

    old_q = agent.q_table[state][action_idx]
    agent.update(state, action_idx, reward, next_state)
    new_q = agent.q_table[state][action_idx]
    agent.save()

    return {
        "old_q_value": round(float(old_q), 4),
        "new_q_value": round(float(new_q), 4),
        "epsilon": round(agent.epsilon, 4),
        "total_updates": agent.total_updates,
        "status": "updated",
    }


def reset_agent():
    """Reset the Q-learning agent (clear Q-table)."""
    agent = get_or_create_agent()
    agent.reset()
    agent.pretrain()
    agent.save()
    return {"status": "reset", "total_updates": agent.total_updates}
