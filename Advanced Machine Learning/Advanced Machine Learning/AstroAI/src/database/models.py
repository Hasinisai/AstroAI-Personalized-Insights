"""
Database Models (schema documentation)
=======================================
This file documents the database schema for reference.
The actual table creation is in database.py using raw SQL.
"""

# Schema documentation only – tables are created in database.py

USER_PROFILES_SCHEMA = """
    user_id       TEXT PRIMARY KEY
    display_name  TEXT
    birth_date    TEXT
    birth_time    TEXT
    birthplace    TEXT
    created_at    TEXT
"""

PREDICTION_HISTORY_SCHEMA = """
    prediction_id  TEXT PRIMARY KEY
    user_id        TEXT  → user_profiles.user_id
    model_name     TEXT
    predicted_category TEXT
    probabilities  TEXT  (JSON)
    chart_summary  TEXT
    created_at     TEXT
"""

FEEDBACK_SCHEMA = """
    feedback_id    TEXT PRIMARY KEY
    prediction_id  TEXT  → prediction_history.prediction_id
    recommendation TEXT
    feedback_value TEXT  (Helpful / Neutral / Not helpful)
    reward         REAL  (+1 / 0 / -1)
    created_at     TEXT
"""

Q_LEARNING_STATE_SCHEMA = """
    state_key    TEXT
    action       INTEGER
    q_value      REAL
    updated_at   TEXT
    PRIMARY KEY (state_key, action)
"""
