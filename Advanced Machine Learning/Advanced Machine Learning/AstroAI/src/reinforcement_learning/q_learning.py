"""
Q-Learning Module
=================
Implements a tabular Q-learning agent for personalized recommendation
selection in the AstroAI application.

Background
----------
Q-learning is a model-free reinforcement learning algorithm that learns
the value (Q-value) of taking an action in a given state:

    Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]

where:
    α  = learning rate     – how much new info overrides old
    γ  = discount factor   – importance of future rewards
    r  = immediate reward  – from user feedback
    s  = current state     – (category, preference, last_feedback)
    a  = action            – which recommendation to show
    ε  = exploration rate  – probability of random action

The agent uses ε-greedy action selection:
  - With probability ε  → explore (random action)
  - With probability 1−ε → exploit (action with highest Q-value)

IMPORTANT:
  This Q-learning agent personalises which interpretation category or
  educational explanation is presented. It does NOT learn to predict
  future events or improve scientific astrology accuracy.
"""

import os
import sys
import pickle
import numpy as np
from typing import Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from config import (
    Q_LEARNING_PARAMS,
    RECOMMENDATION_ACTIONS,
    INTERPRETATION_CATEGORIES,
    Q_LEARNING_AGENT_PATH,
    RANDOM_SEED,
)


class QLearningAgent:
    """
    Tabular Q-learning agent.

    State representation (discrete):
        (predicted_category_idx, user_preference_idx, last_feedback)
        - predicted_category_idx : 0..3  (Personality/Career/Relationships/General)
        - user_preference_idx   : 0..3  (same categories)
        - last_feedback          : 0=negative, 1=neutral, 2=positive

    Actions:
        0..4  (one per RECOMMENDATION_ACTIONS entry)
    """

    def __init__(
        self,
        n_categories: int = 4,
        n_feedback_levels: int = 3,
        n_actions: int = 5,
        params: dict = None,
        seed: int = RANDOM_SEED,
    ):
        self.params = params or Q_LEARNING_PARAMS
        self.n_categories = n_categories
        self.n_feedback_levels = n_feedback_levels
        self.n_actions = n_actions

        self.alpha = self.params["learning_rate"]
        self.gamma = self.params["discount_factor"]
        self.epsilon = self.params["epsilon"]
        self.epsilon_decay = self.params["epsilon_decay"]
        self.epsilon_min = self.params["epsilon_min"]

        self.rng = np.random.RandomState(seed)

        # Q-table shape: (n_categories, n_categories, n_feedback, n_actions)
        self.q_table = np.zeros(
            (n_categories, n_categories, n_feedback_levels, n_actions)
        )
        self.total_updates = 0

    # ── State helpers ─────────────────────────────────────────────────

    def _category_to_idx(self, category: str) -> int:
        try:
            return INTERPRETATION_CATEGORIES.index(category)
        except ValueError:
            return 0

    def _feedback_to_idx(self, feedback: int) -> int:
        """Map reward {-1, 0, +1} to index {0, 1, 2}."""
        return max(0, min(2, feedback + 1))

    def encode_state(
        self,
        predicted_category: str,
        user_preference: str,
        last_feedback: int = 0,
    ) -> Tuple[int, int, int]:
        """Encode the current state as a tuple of indices."""
        cat_idx = self._category_to_idx(predicted_category)
        pref_idx = self._category_to_idx(user_preference)
        fb_idx = self._feedback_to_idx(last_feedback)
        return (cat_idx, pref_idx, fb_idx)

    # ── Action selection ──────────────────────────────────────────────

    def select_action(self, state: Tuple[int, int, int]) -> int:
        """
        ε-greedy action selection.
        Returns an action index (0 .. n_actions-1).
        """
        if self.rng.rand() < self.epsilon:
            return self.rng.randint(self.n_actions)  # explore
        else:
            q_values = self.q_table[state]
            return int(np.argmax(q_values))  # exploit

    def action_name(self, action_idx: int) -> str:
        """Return the human-readable name for an action index."""
        if 0 <= action_idx < len(RECOMMENDATION_ACTIONS):
            return RECOMMENDATION_ACTIONS[action_idx]
        return "Unknown action"

    # ── Q-table update ────────────────────────────────────────────────

    def update(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
    ):
        """
        Q-learning update rule:
        Q(s,a) ← Q(s,a) + α [ r + γ·max_a' Q(s',a') − Q(s,a) ]
        """
        current_q = self.q_table[state][action]
        max_future_q = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * max_future_q
        self.q_table[state][action] = current_q + self.alpha * (td_target - current_q)
        self.total_updates += 1

        # Decay exploration
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── Pre-training ──────────────────────────────────────────────────

    def pretrain(self, n_episodes: int = None):
        """
        Run simulated episodes with synthetic feedback to initialise
        Q-values.  Rewards are assigned based on simple heuristics:
        matching the user's preference yields positive reward.
        """
        if n_episodes is None:
            n_episodes = self.params["num_episodes"]

        for _ in range(n_episodes):
            cat_idx = self.rng.randint(self.n_categories)
            pref_idx = self.rng.randint(self.n_categories)
            fb_idx = self.rng.randint(self.n_feedback_levels)
            state = (cat_idx, pref_idx, fb_idx)

            action = self.select_action(state)

            # Heuristic reward: prefer action that matches user preference
            if action == pref_idx:
                reward = 1.0
            elif action == 4:  # educational explanation is mildly positive
                reward = 0.3
            else:
                reward = -0.5

            next_fb = self._feedback_to_idx(int(np.sign(reward)))
            next_state = (cat_idx, pref_idx, next_fb)
            self.update(state, action, reward, next_state)

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: str = Q_LEARNING_AGENT_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str = Q_LEARNING_AGENT_PATH) -> "QLearningAgent":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Q-learning agent not found at {path}")
        with open(path, "rb") as f:
            return pickle.load(f)

    def reset(self):
        """Reset Q-table and exploration rate."""
        self.q_table = np.zeros_like(self.q_table)
        self.epsilon = self.params["epsilon"]
        self.total_updates = 0
