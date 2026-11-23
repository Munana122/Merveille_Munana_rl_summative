"""Shared helpers for all four algorithms: env factory, networks, saving,
evaluation and logging. Networks are plain ``torch.nn`` modules so a saved
model can be loaded without TorchRL (e.g. inside the TaxMate backend)."""

from __future__ import annotations

import csv
import inspect
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from environment.custom_env import N_ACTIONS, TaxMateEnv
from environment.baselines import run_episode

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"
OBS_DIM = TaxMateEnv.OBS_DIM

EVAL_SEED_START = 10_000   # evaluation seeds never used in training
EVAL_EPISODES = 30


# ----------------------------------------------------------------------------- setup
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_torchrl_env(seed: int, profile: str = "default"):
    """TaxMateEnv wrapped for TorchRL (categorical actions, step counter, episode return)."""
    from torchrl.envs import Compose, GymWrapper, RewardSum, StepCounter, TransformedEnv

    base = GymWrapper(TaxMateEnv(profile=profile), categorical_action_encoding=True)
    env = TransformedEnv(base, Compose(StepCounter(), RewardSum()))
    env.set_seed(seed)
    return env


def exploration(mode: str):
    """Version-tolerant ``set_exploration_type`` context ("random" | "deterministic")."""
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    if mode == "random":
        return set_exploration_type(ExplorationType.RANDOM)
    det = getattr(ExplorationType, "DETERMINISTIC", None) or getattr(ExplorationType, "MODE")
    return set_exploration_type(det)


def compat_kwargs(cls, **kwargs) -> dict:
    """Map argument names across TorchRL versions (e.g. entropy_coef -> entropy_coeff)."""
    aliases = {"entropy_coef": ["entropy_coeff", "entropy_coef"],
               "critic_coef": ["critic_coeff", "critic_coef"]}
    params = inspect.signature(cls.__init__).parameters
    out = {}
    for key, value in kwargs.items():
        for name in aliases.get(key, [key]):
            if name in params:
                out[name] = value
                break
    return out


ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


def build_mlp(in_dim: int, out_dim: int, hidden=(64, 64), activation: str = "tanh") -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), ACTIVATIONS[activation]()]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- save / load
def save_model(path: Path, net: nn.Module, algo: str, kind: str, cfg: dict) -> Path:
    """kind = 'q' (argmax Q-values) or 'policy' (argmax logits)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"algo": algo, "kind": kind, "state_dict": net.state_dict(), "obs_dim": OBS_DIM,
                "n_actions": N_ACTIONS, "hidden": list(cfg["hidden"]), "activation": cfg["activation"],
                "config": cfg}, path)
    return path


def load_policy(path: str | Path):
    """Return (act_fn, meta). act_fn(obs: np.ndarray) -> int, greedy."""
    meta = torch.load(path, map_location="cpu", weights_only=False)
    net = build_mlp(meta["obs_dim"], meta["n_actions"], tuple(meta["hidden"]), meta["activation"])
    net.load_state_dict(meta["state_dict"])
    net.eval()

    def act(obs: np.ndarray) -> int:
        with torch.no_grad():
            out = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(out.argmax(-1).item())

    act.net = net
    return act, meta


def greedy_fn(net: nn.Module):
    def act(obs):
        with torch.no_grad():
            return int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(-1).item())
    return act


# ----------------------------------------------------------------------------- evaluation
def evaluate(act_fn, n_episodes: int = EVAL_EPISODES, profile: str = "default",
             seed_start: int = EVAL_SEED_START) -> dict:
    env = TaxMateEnv(profile=profile)
    res = [run_episode(env, act_fn, seed=seed_start + i) for i in range(n_episodes)]
    returns = np.array([r["return"] for r in res])
    acts = np.concatenate([r["actions"] for r in res])
    return {
        "mean_return": float(returns.mean()), "std_return": float(returns.std()),
        "compliance": float(np.mean([r["compliance_rate"] for r in res])),
        "fines_rwf": float(np.mean([r["fines_rwf"] for r in res])),
        "churn_rate": float(np.mean([r["churned"] for r in res])),
        "action_hist": np.bincount(acts, minlength=N_ACTIONS).tolist(),
        "returns": returns.tolist(),
    }


# ----------------------------------------------------------------------------- logging
class RunLogger:
    def __init__(self, algo: str, run_name: str):
        self.dir = LOG_DIR / algo
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{run_name}.csv"
        self.rows: list[dict] = []
        self.episodes: list[float] = []
        self.t0 = time.time()

    def log(self, **row):
        row["time_s"] = round(time.time() - self.t0, 2)
        self.rows.append(row)

    def add_episodes(self, returns):
        self.episodes.extend(float(r) for r in returns)

    def close(self, summary: dict) -> dict:
        if self.rows:
            keys = sorted({k for r in self.rows for k in r})
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.rows)
        with open(self.path.with_name(self.path.stem + "_episodes.csv"), "w") as f:
            f.write("episode,return\n")
            for i, r in enumerate(self.episodes):
                f.write(f"{i},{r:.4f}\n")
        summary["train_time_s"] = round(time.time() - self.t0, 1)
        summary["train_episodes"] = len(self.episodes)
        with open(self.path.with_name(self.path.stem + "_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        return summary


def finish_run(algo: str, run_name: str, net: nn.Module, kind: str, cfg: dict, logger: RunLogger,
               subdir: str) -> dict:
    """Save model, evaluate greedy policy on seen + harder profile, write summary."""
    model_path = save_model(MODEL_DIR / subdir / f"{algo}_{run_name}.pt", net, algo, kind, cfg)
    act = greedy_fn(net)
    ev = evaluate(act, profile="default")
    ev_hard = evaluate(act, profile="hard")
    summary = {
        "algo": algo, "run": run_name, "config": cfg, "model_path": str(model_path.relative_to(ROOT)),
        "eval": {k: v for k, v in ev.items() if k != "returns"}, "eval_returns": ev["returns"],
        "eval_hard": {k: v for k, v in ev_hard.items() if k != "returns"},
    }
    summary = logger.close(summary)
    print(f"[{algo}:{run_name}] eval {ev['mean_return']:+.1f}±{ev['std_return']:.1f} | "
          f"compliance {ev['compliance']:.0%} | hard {ev_hard['mean_return']:+.1f} | {summary['train_time_s']}s")
    return summary


def run_sweep(train_fn, configs: list[dict], jobs: int = 1, only: list[int] | None = None) -> list[dict]:
    """Run each config (optionally in parallel processes)."""
    todo = [(i, c) for i, c in enumerate(configs) if only is None or i in only]
    if jobs <= 1:
        return [train_fn(c) for _, c in todo]
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(jobs) as pool:
        return pool.map(train_fn, [c for _, c in todo])
