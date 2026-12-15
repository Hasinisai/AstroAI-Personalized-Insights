"""Repository – convenience wrapper over database.py."""

from src.database.database import (
    init_db,
    create_or_get_user,
    save_prediction,
    get_prediction_by_id,
    get_prediction_history,
    save_feedback,
    has_feedback_for_prediction,
    get_feedback_history,
    get_feedback_statistics,
    save_q_values,
    clear_history,
    clear_q_learning_state,
)

__all__ = [
    "init_db",
    "create_or_get_user",
    "save_prediction",
    "get_prediction_by_id",
    "get_prediction_history",
    "save_feedback",
    "has_feedback_for_prediction",
    "get_feedback_history",
    "get_feedback_statistics",
    "save_q_values",
    "clear_history",
    "clear_q_learning_state",
]
