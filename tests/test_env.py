import numpy as np
import pytest

from environment.baselines import RandomPolicy, RuleBasedPolicy, run_episode
from environment.custom_env import N_ACTIONS, TaxMateEnv


def test_reset_and_observation_bounds():
    env = TaxMateEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (TaxMateEnv.OBS_DIM,) and obs.dtype == np.float32
    assert len(TaxMateEnv.OBS_LABELS) == TaxMateEnv.OBS_DIM
    for _ in range(52):
        obs, r, term, trunc, info = env.step(env.action_space.n - 1 if _ % 5 == 0 else 1)
        assert np.all(obs >= 0) and np.all(obs <= 1)
        if term or trunc:
            break


def test_episode_lasts_one_year_when_owner_stays():
    env = TaxMateEnv()
    res = run_episode(env, lambda o: 0, seed=3)
    assert len(res["actions"]) == 52 or res["churned"]


def test_seeded_episodes_are_reproducible():
    a = run_episode(TaxMateEnv(), RandomPolicy(1), seed=42)
    b = run_episode(TaxMateEnv(), RandomPolicy(1), seed=42)
    assert a["return"] == pytest.approx(b["return"]) and a["fines_rwf"] == b["fines_rwf"]


def test_ignoring_the_owner_leads_to_fines():
    env = TaxMateEnv()
    fines = [run_episode(env, lambda o: 0, seed=s)["fines_rwf"] for s in range(20)]
    assert np.mean(fines) > 0


def test_actions_change_future_state():
    """Same seed, different first action -> different owner state later (sequential dynamics)."""
    e1, e2 = TaxMateEnv(), TaxMateEnv()
    e1.reset(seed=5)
    e2.reset(seed=5)
    e1.step(4)  # records nudge
    e2.step(0)  # wait
    assert e1.owner.records != e2.owner.records or e1.owner.fatigue != e2.owner.fatigue


def test_spamming_reminders_can_cause_churn():
    env = TaxMateEnv(profile="hard")
    churn = [run_episode(env, lambda o: 1, seed=s)["churned"] for s in range(40)]
    assert any(churn)


def test_rule_based_beats_random():
    env = TaxMateEnv()
    rule = np.mean([run_episode(env, RuleBasedPolicy(), seed=s)["return"] for s in range(60)])
    rand = np.mean([run_episode(env, RandomPolicy(0), seed=s)["return"] for s in range(60)])
    assert rule > rand


def test_all_actions_valid():
    env = TaxMateEnv()
    env.reset(seed=0)
    for a in range(N_ACTIONS):
        env.step(a)
