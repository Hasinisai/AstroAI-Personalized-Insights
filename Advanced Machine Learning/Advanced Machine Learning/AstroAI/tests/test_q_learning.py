"""
Unit Tests for Q-Learning Agent and RL Recommendation Engine
"""

import pytest
import numpy as np
from src.reinforcement_learning.q_learning import QLearningAgent
from src.reinforcement_learning.recommendation_engine import get_recommendation, submit_feedback


def test_q_learning_agent_init():
    agent = QLearningAgent(seed=42)
    assert agent.q_table.shape == (4, 4, 3, 5)
    assert agent.total_updates == 0


def test_state_encoding():
    agent = QLearningAgent(seed=42)
    state = agent.encode_state("Personality", "Career", 1)
    assert isinstance(state, tuple)
    assert len(state) == 3
    assert state[0] == 0  # Personality
    assert state[1] == 1  # Career
    assert state[2] == 2  # +1 mapped to idx 2


def test_action_selection_and_update():
    agent = QLearningAgent(seed=42)
    state = (0, 1, 1)
    action = agent.select_action(state)
    assert 0 <= action < 5

    old_q = agent.q_table[state][action]
    next_state = (0, 1, 2)
    agent.update(state, action, reward=1.0, next_state=next_state)
    new_q = agent.q_table[state][action]

    assert agent.total_updates == 1
    assert new_q > old_q  # positive reward increases Q-value


def test_recommendation_and_feedback():
    rec = get_recommendation("Career", "Relationships", 0)
    assert "action_idx" in rec
    assert "interpretation_text" in rec
    assert 0 <= rec["action_idx"] < 5

    res = submit_feedback(rec["state"], rec["action_idx"], reward=1.0)
    assert res["status"] == "updated"
    assert "new_q_value" in res
