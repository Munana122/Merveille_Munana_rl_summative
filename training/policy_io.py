"""Integration path: how the TaxMate app would use a trained agent.

A trained model is a plain PyTorch state dict (models/<dqn|pg>/*.pt). The
``TaxMateAdvisor`` below loads it without TorchRL and turns a business owner's
weekly snapshot into a recommended intervention plus the bilingual message to
send. The TaxMate backend can call ``recommend()`` from its weekly scheduler;
``to_json`` gives the payload a web or mobile front-end would consume.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from environment.custom_env import ACTION_NAMES, ACTIONS, TaxMateEnv
from training.common import ROOT, load_policy


def find_best_model(algo: str | None = None) -> tuple[Path | None, dict | None]:
    """Best saved model by evaluation return (optionally restricted to one algorithm)."""
    best, best_score = None, -np.inf
    for sp in (ROOT / "logs").glob("*/*_summary.json"):
        s = json.loads(sp.read_text())
        if algo and s["algo"] != algo:
            continue
        if s["eval"]["mean_return"] > best_score and (ROOT / s["model_path"]).exists():
            best, best_score = s, s["eval"]["mean_return"]
    return (ROOT / best["model_path"], best) if best else (None, None)


class TaxMateAdvisor:
    def __init__(self, model_path: str | Path):
        self.act, self.meta = load_policy(model_path)

    def recommend(self, env: TaxMateEnv, obs: np.ndarray) -> dict:
        a = self.act(obs)
        en, rw = env.message_for(a)
        nxt = env.next_obligation()
        return {
            "action_id": a, "action": ACTION_NAMES[a], "description": ACTIONS[a][1],
            "message": {"en": en, "rw": rw},
            "next_obligation": None if nxt is None else {"kind": nxt.kind, "label": nxt.label,
                                                         "due_day": nxt.due, "est_amount_rwf": round(nxt.amount)},
            "model": {"algo": self.meta["algo"], "run": self.meta["config"].get("name")},
        }

    @staticmethod
    def to_json(rec: dict) -> str:
        return json.dumps(rec, ensure_ascii=False, indent=2)
