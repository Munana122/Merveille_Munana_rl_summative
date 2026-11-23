"""Turn training logs into the report's figures and hyperparameter tables.

    uv run python -m training.analyze

Writes to assets/:
  fig1_comparative_rewards.png   best run of each algorithm + baselines
  fig2_dqn_objective.png         DQN TD loss and Q-value for all runs
  fig3_pg_entropy.png            policy entropy for REINFORCE / PPO / A2C
  fig4_convergence.png           all 10 learning curves per algorithm
  fig5_generalisation.png        eval on unseen seeds + harder owner profile
  fig6_action_mix.png            what each best agent actually does
  tables/<algo>_table.md         hyperparameter tables for the report
  results_summary.csv            one row per run
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from environment.baselines import RandomPolicy, RuleBasedPolicy
from environment.custom_env import ACTION_NAMES
from training.common import ASSET_DIR, LOG_DIR, evaluate

ALGOS = ["dqn", "reinforce", "ppo", "a2c"]
LABEL = {"dqn": "DQN", "reinforce": "REINFORCE", "ppo": "PPO", "a2c": "A2C"}
COLOR = {"dqn": "#2a6fdb", "reinforce": "#e8833a", "ppo": "#2f9e62", "a2c": "#b04ad6"}
TABLE_COLS = {
    "dqn": ["lr", "gamma", "batch_size", "buffer_size", "eps_end", "eps_decay_frac", "target_update",
            "target_interval", "double_dqn", "loss"],
    "reinforce": ["lr", "gamma", "episodes_per_batch", "baseline", "normalize_returns", "entropy_coef", "hidden"],
    "ppo": ["lr", "gamma", "lmbda", "clip_epsilon", "entropy_coef", "epochs", "frames_per_batch", "minibatch_size"],
    "a2c": ["lr", "gamma", "lmbda", "entropy_coef", "critic_coef", "frames_per_batch"],
}
SMOOTH = 50


def load_runs() -> dict[str, list[dict]]:
    runs = {}
    for algo in ALGOS:
        out = []
        for sp in sorted((LOG_DIR / algo).glob("*_summary.json")):
            s = json.loads(sp.read_text())
            stem = sp.name.replace("_summary.json", "")
            s["curve"] = pd.read_csv(sp.with_name(f"{stem}.csv")) if sp.with_name(f"{stem}.csv").exists() else None
            s["episodes"] = pd.read_csv(sp.with_name(f"{stem}_episodes.csv"))["return"].to_numpy()
            out.append(s)
        if out:
            runs[algo] = out
    return runs


def smooth(x, w=SMOOTH):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def episodes_to_converge(returns, frac=0.9):
    """First episode where the smoothed curve reaches `frac` of the way from its start to its final level."""
    s = smooth(returns)
    if len(s) < 2 * SMOOTH:
        return np.nan
    start, final = s[SMOOTH - 1], np.mean(s[-SMOOTH:])
    target = start + frac * (final - start)
    idx = np.where(s >= target)[0] if final >= start else np.where(s <= target)[0]
    return int(idx[0]) if len(idx) else np.nan


def best_run(runs):
    return max(runs, key=lambda r: r["eval"]["mean_return"])


def main():
    ASSET_DIR.mkdir(exist_ok=True)
    (ASSET_DIR / "tables").mkdir(exist_ok=True)
    runs = load_runs()
    if not runs:
        raise SystemExit("No logs found. Train first: uv run main.py train --algo all --sweep")

    base = {name: (evaluate(pol), evaluate(pol, profile="hard"))
            for name, pol in [("random", RandomPolicy(0)), ("rule_based", RuleBasedPolicy())]}

    # ---------------- results table + markdown tables
    rows = []
    for algo, rs in runs.items():
        md = ["| Run | Change | " + " | ".join(TABLE_COLS[algo]) + " | Eval return | Compliance | Fines (RWF) | Hard-profile return | Episodes to converge |",
              "|" + "---|" * (len(TABLE_COLS[algo]) + 7)]
        for r in rs:
            c = r["config"]
            conv = episodes_to_converge(r["episodes"])
            row = {"algo": algo, "run": r["run"], "note": c.get("note", ""),
                   **{k: c.get(k) for k in TABLE_COLS[algo]},
                   "eval_mean": r["eval"]["mean_return"], "eval_std": r["eval"]["std_return"],
                   "compliance": r["eval"]["compliance"], "fines_rwf": r["eval"]["fines_rwf"],
                   "churn": r["eval"]["churn_rate"], "hard_eval_mean": r["eval_hard"]["mean_return"],
                   "episodes_to_converge": conv, "train_time_s": r.get("train_time_s")}
            rows.append(row)
            vals = " | ".join(str(tuple(c[k]) if isinstance(c.get(k), list) else c.get(k)) for k in TABLE_COLS[algo])
            md.append(f"| {r['run']} | {c.get('note', '')} | {vals} | {row['eval_mean']:+.1f} ± {row['eval_std']:.1f} | "
                      f"{row['compliance']:.0%} | {row['fines_rwf']:,.0f} | {row['hard_eval_mean']:+.1f} | "
                      f"{'-' if np.isnan(conv) else int(conv)} |")
        (ASSET_DIR / "tables" / f"{algo}_table.md").write_text("\n".join(md) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(ASSET_DIR / "results_summary.csv", index=False)

    best = {algo: best_run(rs) for algo, rs in runs.items()}

    # ---------------- fig 1: comparative rewards
    fig, ax = plt.subplots(figsize=(9, 5))
    for algo, r in best.items():
        ax.plot(smooth(r["episodes"]), color=COLOR[algo], lw=2, label=f"{LABEL[algo]} ({r['run']})")
    for name, ls in [("rule_based", "--"), ("random", ":")]:
        ax.axhline(base[name][0]["mean_return"], color="grey", ls=ls, lw=1.2, label=f"{name.replace('_', '-')} baseline")
    ax.set(xlabel="Training episode (1 episode = 52 weeks)", ylabel=f"Episode return ({SMOOTH}-ep. moving avg)",
           title="Training reward: best configuration of each algorithm")
    ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "fig1_comparative_rewards.png", dpi=160)
    plt.close(fig)

    # ---------------- fig 2: DQN objective
    if "dqn" in runs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for r in runs["dqn"]:
            cv = r["curve"]
            lw, alpha = (2.2, 1) if r is best["dqn"] else (1, .45)
            axes[0].plot(cv["frames"], smooth(cv["loss"], 10), lw=lw, alpha=alpha, label=r["run"])
            axes[1].plot(cv["frames"], smooth(cv["q_value"], 10), lw=lw, alpha=alpha, label=r["run"])
        axes[0].set(xlabel="Environment frames", ylabel="TD loss", title="DQN objective (TD loss)", yscale="log")
        axes[1].set(xlabel="Environment frames", ylabel="Mean Q(s, a)", title="DQN value estimates")
        for a in axes:
            a.grid(alpha=.3)
        axes[1].legend(fontsize=7, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(ASSET_DIR / "fig2_dqn_objective.png", dpi=160)
        plt.close(fig)

    # ---------------- fig 3: PG entropy
    pg = [a for a in ("reinforce", "ppo", "a2c") if a in runs]
    if pg:
        fig, axes = plt.subplots(1, len(pg), figsize=(5 * len(pg), 4.2), squeeze=False)
        for ax, algo in zip(axes[0], pg):
            for r in runs[algo]:
                cv = r["curve"]
                lw, alpha = (2.2, 1) if r is best[algo] else (1, .4)
                ax.plot(cv["frames"], smooth(cv["entropy"], 5), lw=lw, alpha=alpha,
                        color=COLOR[algo] if r is best[algo] else None, label=r["run"])
            ax.axhline(np.log(len(ACTION_NAMES)), color="grey", ls=":", lw=1)
            ax.set(xlabel="Environment frames", ylabel="Policy entropy (nats)", title=f"{LABEL[algo]} entropy")
            ax.grid(alpha=.3)
        axes[0][-1].legend(fontsize=7, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(ASSET_DIR / "fig3_pg_entropy.png", dpi=160)
        plt.close(fig)

    # ---------------- fig 4: convergence (all runs)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, algo in zip(axes.flat, ALGOS):
        for r in runs.get(algo, []):
            lw, alpha = (2.2, 1) if r is best[algo] else (1, .45)
            ax.plot(smooth(r["episodes"]), lw=lw, alpha=alpha, label=f"{r['run']}: {r['config'].get('note', '')[:28]}")
        ax.axhline(base["rule_based"][0]["mean_return"], color="grey", ls="--", lw=1)
        ax.set(title=f"{LABEL[algo]}: all hyperparameter runs", xlabel="Episode", ylabel="Return (smoothed)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "fig4_convergence.png", dpi=160)
    plt.close(fig)

    # ---------------- fig 5: generalisation
    names = [LABEL[a] for a in best] + ["Rule-based", "Random"]
    seen = [r["eval"]["mean_return"] for r in best.values()] + [base["rule_based"][0]["mean_return"], base["random"][0]["mean_return"]]
    seen_sd = [r["eval"]["std_return"] for r in best.values()] + [base["rule_based"][0]["std_return"], base["random"][0]["std_return"]]
    hard = [r["eval_hard"]["mean_return"] for r in best.values()] + [base["rule_based"][1]["mean_return"], base["random"][1]["mean_return"]]
    hard_sd = [r["eval_hard"]["std_return"] for r in best.values()] + [base["rule_based"][1]["std_return"], base["random"][1]["std_return"]]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - .2, seen, .4, yerr=seen_sd, capsize=3, label="Unseen seeds, training profile", color="#2a6fdb")
    ax.bar(x + .2, hard, .4, yerr=hard_sd, capsize=3, label="Harder owner profile (never trained on)", color="#e8833a")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(x, names)
    ax.set(ylabel="Mean episode return (30 episodes)", title="Generalisation of the greedy policies")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "fig5_generalisation.png", dpi=160)
    plt.close(fig)

    # ---------------- fig 6: action mix
    fig, ax = plt.subplots(figsize=(10, 4.5))
    mix_rows = {LABEL[a]: np.array(r["eval"]["action_hist"], float) for a, r in best.items()}
    mix_rows["Rule-based"] = np.array(base["rule_based"][0]["action_hist"], float)
    left = np.zeros(len(mix_rows))
    cmap = plt.get_cmap("tab10")
    for k, act in enumerate(ACTION_NAMES):
        vals = np.array([v[k] / v.sum() for v in mix_rows.values()])
        ax.barh(list(mix_rows), vals, left=left, color=cmap(k), label=act.replace("_", " ").lower())
        left += vals
    ax.set(xlabel="Share of weekly actions (evaluation)", title="What each best agent does")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "fig6_action_mix.png", dpi=160)
    plt.close(fig)

    print("\nBest run per algorithm (greedy policy, 30 unseen episodes):")
    for algo, r in best.items():
        e, h = r["eval"], r["eval_hard"]
        print(f"  {LABEL[algo]:10s} {r['run']}  return {e['mean_return']:+6.1f} ± {e['std_return']:4.1f} | "
              f"compliance {e['compliance']:.0%} | fines {e['fines_rwf']:>10,.0f} RWF | hard {h['mean_return']:+6.1f}")
    for name, (e, h) in base.items():
        print(f"  {name:10s}        return {e['mean_return']:+6.1f} ± {e['std_return']:4.1f} | "
              f"compliance {e['compliance']:.0%} | fines {e['fines_rwf']:>10,.0f} RWF | hard {h['mean_return']:+6.1f}")
    print(f"\nFigures and tables written to {ASSET_DIR}")
    return df


if __name__ == "__main__":
    main()
