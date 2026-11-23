"""Hyperparameter sweeps: 10 meaningfully different runs per algorithm.

Every run gets the same frame budget (``TOTAL_FRAMES`` environment steps) and
the same seed, so differences come from the hyperparameters. Each run changes
one or two settings from the baseline (run 01) so the effect can be attributed.
"""

from __future__ import annotations

TOTAL_FRAMES = 100_000
SEED = 7


def _variants(base: dict, changes: list[tuple[str, dict]]) -> list[dict]:
    out = []
    for i, (note, delta) in enumerate(changes, start=1):
        cfg = {**base, **delta, "name": f"run{i:02d}", "note": note}
        out.append(cfg)
    return out


# --------------------------------------------------------------------------- DQN
DQN_BASE = dict(lr=1e-3, gamma=0.99, batch_size=64, buffer_size=50_000, eps_start=1.0, eps_end=0.05,
                eps_decay_frac=0.4, target_update="hard", target_interval=500, tau=0.005, double_dqn=False,
                hidden=(128, 128), activation="relu", loss="l2", frames_per_batch=104, updates_per_batch=4,
                init_random_frames=2_000, max_grad_norm=10.0, total_frames=TOTAL_FRAMES, seed=SEED)
DQN_CONFIGS = _variants(DQN_BASE, [
    ("baseline", {}),
    ("lower learning rate", dict(lr=1e-4)),
    ("higher learning rate", dict(lr=5e-3)),
    ("short horizon gamma=0.90", dict(gamma=0.90)),
    ("small replay buffer (5k)", dict(buffer_size=5_000)),
    ("large batch 256", dict(batch_size=256)),
    ("fast epsilon decay (10%)", dict(eps_decay_frac=0.1)),
    ("slow epsilon decay (80%), higher floor", dict(eps_decay_frac=0.8, eps_end=0.1)),
    ("soft target updates tau=0.005", dict(target_update="soft")),
    ("double DQN + smooth L1 + infrequent hard target", dict(double_dqn=True, loss="smooth_l1", target_interval=2_000)),
])

# --------------------------------------------------------------------------- REINFORCE
REINFORCE_BASE = dict(lr=1e-3, gamma=0.99, episodes_per_batch=8, baseline="mean", entropy_coef=0.0,
                      normalize_returns=True, hidden=(64, 64), activation="tanh", max_grad_norm=1.0,
                      total_frames=TOTAL_FRAMES, seed=SEED)
REINFORCE_CONFIGS = _variants(REINFORCE_BASE, [
    ("baseline (mean baseline, normalised returns)", {}),
    ("no baseline, raw returns", dict(baseline="none", normalize_returns=False)),
    ("lower learning rate", dict(lr=3e-4)),
    ("higher learning rate", dict(lr=3e-3)),
    ("gamma=0.95", dict(gamma=0.95)),
    ("1 episode per update (high variance)", dict(episodes_per_batch=1)),
    ("32 episodes per update", dict(episodes_per_batch=32)),
    ("entropy bonus 0.01", dict(entropy_coef=0.01)),
    ("entropy bonus 0.05", dict(entropy_coef=0.05)),
    ("bigger net 128x128 relu", dict(hidden=(128, 128), activation="relu")),
])

# --------------------------------------------------------------------------- PPO
PPO_BASE = dict(lr=3e-4, gamma=0.99, lmbda=0.95, clip_epsilon=0.2, entropy_coef=0.01, critic_coef=0.5,
                epochs=4, frames_per_batch=1_040, minibatch_size=260, hidden=(64, 64), activation="tanh",
                max_grad_norm=0.5, loss_critic_type="smooth_l1", total_frames=TOTAL_FRAMES, seed=SEED)
PPO_CONFIGS = _variants(PPO_BASE, [
    ("baseline", {}),
    ("lower learning rate", dict(lr=1e-4)),
    ("higher learning rate", dict(lr=1e-3)),
    ("tight clip 0.1", dict(clip_epsilon=0.1)),
    ("loose clip 0.3", dict(clip_epsilon=0.3)),
    ("no entropy bonus", dict(entropy_coef=0.0)),
    ("high entropy 0.05", dict(entropy_coef=0.05)),
    ("GAE lambda 0.8 (more bias, less variance)", dict(lmbda=0.8)),
    ("10 epochs per batch", dict(epochs=10)),
    ("small rollouts 260 frames, minibatch 65", dict(frames_per_batch=260, minibatch_size=65)),
])

# --------------------------------------------------------------------------- A2C
A2C_BASE = dict(lr=7e-4, gamma=0.99, lmbda=1.0, entropy_coef=0.01, critic_coef=0.5, frames_per_batch=260,
                hidden=(64, 64), activation="tanh", max_grad_norm=0.5, loss_critic_type="smooth_l1",
                total_frames=TOTAL_FRAMES, seed=SEED)
A2C_CONFIGS = _variants(A2C_BASE, [
    ("baseline (n-step returns, lambda=1)", {}),
    ("lower learning rate", dict(lr=2e-4)),
    ("higher learning rate", dict(lr=2e-3)),
    ("GAE lambda 0.95", dict(lmbda=0.95)),
    ("gamma=0.95", dict(gamma=0.95)),
    ("no entropy bonus", dict(entropy_coef=0.0)),
    ("high entropy 0.05", dict(entropy_coef=0.05)),
    ("critic coef 1.0", dict(critic_coef=1.0)),
    ("short rollouts 52 frames", dict(frames_per_batch=52)),
    ("long rollouts 1040 frames", dict(frames_per_batch=1_040)),
])

ALL_CONFIGS = {"dqn": DQN_CONFIGS, "reinforce": REINFORCE_CONFIGS, "ppo": PPO_CONFIGS, "a2c": A2C_CONFIGS}
