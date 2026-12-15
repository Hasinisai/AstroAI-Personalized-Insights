"""
Database Module
===============
SQLite database for storing user profiles, prediction history,
feedback, and Q-learning state.

Uses parameterised queries throughout to prevent SQL injection.
Includes safe schema migrations to ensure all required fields are present.
"""

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import DATABASE_PATH


def _get_connection(db_path: str = DATABASE_PATH) -> sqlite3.Connection:
    """Open (or create) the SQLite database and return a connection."""
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _ensure_column(cursor: sqlite3.Cursor, table_name: str, column_name: str, column_type: str):
    """Safely add a column to a table if it does not already exist."""
    cursor.execute(f"PRAGMA table_info({table_name});")
    existing_cols = [row[1] for row in cursor.fetchall()]
    if column_name not in existing_cols:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type};")


def init_db(db_path: str = DATABASE_PATH):
    """Create tables if they don't exist and run safe column migrations."""
    conn = _get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id       TEXT PRIMARY KEY,
            display_name  TEXT,
            birth_date    TEXT,
            birth_time    TEXT,
            birthplace    TEXT,
            created_at    TEXT DEFAULT (datetime('now'))
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            prediction_id      TEXT PRIMARY KEY,
            user_id            TEXT,
            model_name         TEXT,
            predicted_category TEXT,
            probabilities      TEXT,
            chart_summary      TEXT,
            model_accuracy     REAL,
            recommended_action TEXT,
            state_key          TEXT,
            created_at         TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (user_id) REFERENCES user_profiles(user_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            feedback_id        TEXT PRIMARY KEY,
            prediction_id      TEXT,
            recommendation     TEXT,
            feedback_value     TEXT,
            reward             REAL,
            improvement_notes  TEXT,
            state_key          TEXT,
            action_idx         INTEGER,
            old_q_value        REAL,
            new_q_value        REAL,
            created_at         TEXT DEFAULT (datetime('now')),
            FOREIGN KEY (prediction_id) REFERENCES prediction_history(prediction_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS q_learning_state (
            state_key    TEXT,
            action       INTEGER,
            q_value      REAL,
            updated_at   TEXT DEFAULT (datetime('now')),
            PRIMARY KEY (state_key, action)
        )
    """)

    # Migrations for tables that may have been created with older schemas
    _ensure_column(cursor, "prediction_history", "model_accuracy", "REAL")
    _ensure_column(cursor, "prediction_history", "recommended_action", "TEXT")
    _ensure_column(cursor, "prediction_history", "state_key", "TEXT")

    _ensure_column(cursor, "feedback", "improvement_notes", "TEXT")
    _ensure_column(cursor, "feedback", "state_key", "TEXT")
    _ensure_column(cursor, "feedback", "action_idx", "INTEGER")
    _ensure_column(cursor, "feedback", "old_q_value", "REAL")
    _ensure_column(cursor, "feedback", "new_q_value", "REAL")

    conn.commit()
    conn.close()


# ── User Profiles ─────────────────────────────────────────────────────────

def create_or_get_user(
    display_name: str = "",
    birth_date: str = "",
    birth_time: str = "",
    birthplace: str = "",
    db_path: str = DATABASE_PATH,
) -> str:
    """Create a user profile and return the user_id."""
    init_db(db_path)
    conn = _get_connection(db_path)
    user_id = str(uuid.uuid4())[:8]
    conn.execute(
        "INSERT INTO user_profiles (user_id, display_name, birth_date, birth_time, birthplace) "
        "VALUES (?, ?, ?, ?, ?)",
        (user_id, display_name or "AstroAI User", birth_date, birth_time, birthplace),
    )
    conn.commit()
    conn.close()
    return user_id


# ── Prediction History ────────────────────────────────────────────────────

def save_prediction(
    user_id: str,
    model_name: str,
    predicted_category: str,
    probabilities: dict,
    chart_summary: str = "",
    model_accuracy: Optional[float] = None,
    recommended_action: Optional[str] = None,
    state_key: Optional[str] = None,
    db_path: str = DATABASE_PATH,
) -> str:
    """Save a prediction and return its unique ID."""
    init_db(db_path)
    conn = _get_connection(db_path)
    pred_id = str(uuid.uuid4())[:8]
    conn.execute(
        "INSERT INTO prediction_history "
        "(prediction_id, user_id, model_name, predicted_category, probabilities, "
        "chart_summary, model_accuracy, recommended_action, state_key) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            pred_id,
            user_id,
            model_name,
            predicted_category,
            json.dumps(probabilities),
            chart_summary,
            model_accuracy,
            recommended_action,
            state_key,
        ),
    )
    conn.commit()
    conn.close()
    return pred_id


def get_prediction_by_id(prediction_id: str, db_path: str = DATABASE_PATH) -> Optional[dict]:
    """Retrieve a single prediction by its prediction_id."""
    init_db(db_path)
    conn = _get_connection(db_path)
    row = conn.execute(
        "SELECT * FROM prediction_history WHERE prediction_id = ?",
        (prediction_id,),
    ).fetchone()
    conn.close()
    if row:
        d = dict(row)
        try:
            d["probabilities"] = json.loads(d.get("probabilities", "{}"))
        except Exception:
            pass
        return d
    return None


def get_prediction_history(
    user_id: str = None,
    limit: int = 50,
    db_path: str = DATABASE_PATH,
) -> List[dict]:
    """Retrieve prediction history."""
    init_db(db_path)
    conn = _get_connection(db_path)
    if user_id:
        rows = conn.execute(
            "SELECT * FROM prediction_history WHERE user_id = ? "
            "ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM prediction_history ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Feedback ──────────────────────────────────────────────────────────────

def has_feedback_for_prediction(prediction_id: str, db_path: str = DATABASE_PATH) -> bool:
    """Check if feedback has already been submitted for a given prediction."""
    if not prediction_id:
        return False
    init_db(db_path)
    conn = _get_connection(db_path)
    row = conn.execute(
        "SELECT 1 FROM feedback WHERE prediction_id = ? LIMIT 1",
        (prediction_id,),
    ).fetchone()
    conn.close()
    return row is not None


def save_feedback(
    prediction_id: str,
    recommendation: str,
    feedback_value: str,
    reward: float,
    improvement_notes: str = "",
    state_key: str = "",
    action_idx: Optional[int] = None,
    old_q_value: Optional[float] = None,
    new_q_value: Optional[float] = None,
    db_path: str = DATABASE_PATH,
) -> str:
    """Save user feedback for a prediction. Prevents duplicate submissions."""
    init_db(db_path)
    if has_feedback_for_prediction(prediction_id, db_path):
        raise ValueError(f"Feedback for prediction '{prediction_id}' has already been submitted.")

    conn = _get_connection(db_path)
    fb_id = str(uuid.uuid4())[:8]
    conn.execute(
        "INSERT INTO feedback "
        "(feedback_id, prediction_id, recommendation, feedback_value, reward, "
        "improvement_notes, state_key, action_idx, old_q_value, new_q_value) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            fb_id,
            prediction_id,
            recommendation,
            feedback_value,
            reward,
            improvement_notes,
            state_key,
            action_idx,
            old_q_value,
            new_q_value,
        ),
    )
    conn.commit()
    conn.close()
    return fb_id


def get_feedback_history(limit: int = 50, db_path: str = DATABASE_PATH) -> List[dict]:
    """Retrieve feedback history."""
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_feedback_statistics(db_path: str = DATABASE_PATH) -> Dict[str, Any]:
    """
    Compute aggregate feedback counts and reward metrics for the
    Q-learning transparency section.
    """
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        "SELECT feedback_value, reward, old_q_value, new_q_value, created_at FROM feedback"
    ).fetchall()
    conn.close()

    total = len(rows)
    helpful = sum(1 for r in rows if r["reward"] > 0)
    neutral = sum(1 for r in rows if r["reward"] == 0)
    not_helpful = sum(1 for r in rows if r["reward"] < 0)

    latest_update = None
    if rows:
        last = rows[-1]
        old_q = last["old_q_value"]
        new_q = last["new_q_value"]
        if old_q is not None and new_q is not None:
            latest_update = {
                "old_q": round(old_q, 4),
                "new_q": round(new_q, 4),
                "delta": round(new_q - old_q, 4),
                "feedback": last["feedback_value"],
                "timestamp": last["created_at"],
            }

    return {
        "total_feedback": total,
        "helpful_count": helpful,
        "neutral_count": neutral,
        "not_helpful_count": not_helpful,
        "latest_update": latest_update,
    }


# ── Q-learning State ─────────────────────────────────────────────────────

def save_q_values(state_key: str, action: int, q_value: float, db_path: str = DATABASE_PATH):
    """Upsert a Q-value."""
    init_db(db_path)
    conn = _get_connection(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO q_learning_state (state_key, action, q_value, updated_at) "
        "VALUES (?, ?, ?, datetime('now'))",
        (state_key, action, q_value),
    )
    conn.commit()
    conn.close()


# ── Cleanup ───────────────────────────────────────────────────────────────

def clear_history(user_id: str = None, db_path: str = DATABASE_PATH):
    """Delete prediction & feedback history."""
    init_db(db_path)
    conn = _get_connection(db_path)
    if user_id:
        conn.execute("DELETE FROM feedback WHERE prediction_id IN "
                     "(SELECT prediction_id FROM prediction_history WHERE user_id = ?)",
                     (user_id,))
        conn.execute("DELETE FROM prediction_history WHERE user_id = ?", (user_id,))
    else:
        conn.execute("DELETE FROM feedback")
        conn.execute("DELETE FROM prediction_history")
    conn.commit()
    conn.close()


def clear_q_learning_state(db_path: str = DATABASE_PATH):
    """Clear all Q-learning state from the database."""
    init_db(db_path)
    conn = _get_connection(db_path)
    conn.execute("DELETE FROM q_learning_state")
    conn.commit()
    conn.close()
