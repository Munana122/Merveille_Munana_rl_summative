"""Non-learning reference policies used to put the RL results in context."""

from __future__ import annotations

import numpy as np

from environment.custom_env import ACTION_NAMES, TaxMateEnv

A = {name: i for i, name in enumerate(ACTION_NAMES)}


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(len(ACTION_NAMES)))


class RuleBasedPolicy:
    """What a sensible hand-written TaxMate notification schedule would do."""

    name = "rule_based"

    def __call__(self, obs: np.ndarray) -> int:
        lab = {k: obs[i] for i, k in enumerate(TaxMateEnv.OBS_LABELS)}
        days = lab["days_to_next_deadline"] * 90
        if lab["late_outstanding"] > 0 or (lab["next_window_open"] and days <= 7):
            return A["FILING_WALKTHROUGH"]
        if lab["next_window_open"] and lab["next_awareness"] < 0.5:
            return A["DEADLINE_REMINDER"]
        if lab["records_completeness"] < 0.35:
            return A["RECORDS_NUDGE"]
        if days <= 21 and lab["cash_set_aside"] < 0.4:
            return A["TAX_CALCULATOR"]
        if lab["literacy_estimate"] < 0.4 and lab["messages_last_4w"] < 0.5:
            return A["EXPLAIN_KINYARWANDA"] if lab["prefers_kinyarwanda"] > 0.5 else A["EXPLAIN_ENGLISH"]
        return A["WAIT"]


def run_episode(env: TaxMateEnv, policy, seed: int | None = None) -> dict:
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    actions = []
    while not done:
        a = policy(obs)
        actions.append(a)
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
    return {"return": total, "actions": actions, **info}
