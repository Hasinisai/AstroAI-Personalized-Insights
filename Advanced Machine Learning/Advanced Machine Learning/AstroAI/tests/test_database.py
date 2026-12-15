"""
Unit Tests for SQLite Database Storage and History
"""

import pytest
import os
import tempfile
from src.database.database import (
    init_db,
    create_or_get_user,
    save_prediction,
    get_prediction_history,
    save_feedback,
    get_feedback_history,
    clear_history,
)


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_db_lifecycle(temp_db):
    init_db(temp_db)

    # 1. User profile
    user_id = create_or_get_user(display_name="Test Voyager", db_path=temp_db)
    assert user_id is not None
    assert len(user_id) > 0

    # 2. Prediction saving
    probs = {"Personality": 0.8, "Career": 0.1, "Relationships": 0.05, "General": 0.05}
    pred_id = save_prediction(
        user_id=user_id,
        model_name="random_forest",
        predicted_category="Personality",
        probabilities=probs,
        chart_summary="Sun: Aries, Moon: Leo",
        db_path=temp_db
    )
    assert pred_id is not None

    preds = get_prediction_history(user_id=user_id, db_path=temp_db)
    assert len(preds) == 1
    assert preds[0]["predicted_category"] == "Personality"

    # 3. Feedback saving
    fb_id = save_feedback(
        prediction_id=pred_id,
        recommendation="Personality Deep-Dive",
        feedback_value="Helpful",
        reward=1.0,
        db_path=temp_db
    )
    assert fb_id is not None

    fbs = get_feedback_history(db_path=temp_db)
    assert len(fbs) == 1
    assert fbs[0]["feedback_value"] == "Helpful"

    # 4. Clear history
    clear_history(db_path=temp_db)
    assert len(get_prediction_history(db_path=temp_db)) == 0
    assert len(get_feedback_history(db_path=temp_db)) == 0
