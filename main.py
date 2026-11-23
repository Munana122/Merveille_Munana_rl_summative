"""TaxMate RL - entry point.

    uv run main.py                         # watch the best trained agent (GUI + verbose terminal)
    uv run main.py play --algo ppo         # a specific algorithm's best run
    uv run main.py play --algo rule_based  # hand-written baseline, works before training
    uv run main.py train --algo all --sweep --jobs 4
    uv run main.py analyze                 # figures + hyperparameter tables in assets/
    uv run main.py evaluate                # compare best agents and baselines
    uv run main.py recommend               # JSON advice payload (integration demo)
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from environment.custom_env import ACTION_NAMES, TaxMateEnv, day_to_str

BANNER = """
==============================================================================
 TaxMate RL  |  Reinforcement-learning coach for Rwandan small-business taxes
------------------------------------------------------------------------------
 Problem   : owners miss RRA deadlines (VAT, PAYE, income tax) because of
             missing or late information, and pay fixed + 20/40/60% fines.
 Agent     : TaxMate chooses one weekly intervention - remind, teach in
             Kinyarwanda/English, nudge record keeping, run the calculator,
             guide filing, escalate to an accountant - or stay silent.
 Objective : maximise on-time filings and minimise fines over a 52-week year
             without spamming the owner into abandoning the app.
 Reward    : +5 on-time filing, +1 late filing, -1 per 25,000 RWF of fines,
             -0.1 per message, -2 accountant fee, -15 if the owner churns.
==============================================================================
"""


def _policy(algo: str, model: str | None):
    from environment.baselines import RandomPolicy, RuleBasedPolicy

    if algo == "rule_based":
        return RuleBasedPolicy(), "rule-based baseline"
    if algo == "random":
        return RandomPolicy(0), "random baseline"
    from training.common import load_policy
    from training.policy_io import find_best_model

    path = model
    if path is None:
        path, summary = find_best_model(None if algo == "best" else algo)
        if path is None:
            print(f"No trained model found for '{algo}'. Falling back to the rule-based baseline.\n"
                  f"Train first with: uv run main.py train --algo all --sweep")
            return RuleBasedPolicy(), "rule-based baseline (no model yet)"
    act, meta = load_policy(path)
    return act, f"{meta['algo'].upper()} {meta['config'].get('name', '')} ({path})"


def cmd_play(a):
    print(BANNER)
    policy, desc = _policy(a.algo, a.model)
    print(f" Policy    : {desc}")
    print(f" Profile   : {a.profile}   seed: {a.seed}   episodes: {a.episodes}\n")
    render = None if a.no_render else "human"
    env = TaxMateEnv(render_mode=render, profile=a.profile)
    if render:
        env.metadata["render_fps"] = a.fps
    totals = []
    for ep in range(a.episodes):
        obs, info = env.reset(seed=a.seed + ep)
        o = env.owner
        print(f"--- Episode {ep + 1}: turnover {o.turnover / 1e6:,.0f}M RWF | {o.employees} staff | "
              f"{'VAT' if o.vat_registered else 'no VAT'} | prefers {'Kinyarwanda' if o.lang_rw else 'English'} | "
              f"{len(env.obligations)} obligations this year")
        print(f"{'wk':>3} {'date':>7}  {'action':<20} {'read':<5} {'reward':>7} {'return':>7}  events")
        ret, done = 0.0, False
        while not done:
            action = policy(obs)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            done = term or trunc
            ev = "; ".join(env.last_event["events"])
            read = "yes" if env.last_event["read"] else ("-" if action == 0 else "no")
            print(f"{env.week:>3} {day_to_str(7 * (env.week - 1)):>7}  {ACTION_NAMES[action]:<20} {read:<5} "
                  f"{r:>+7.2f} {ret:>+7.1f}  {ev}")
        print(f"=== Episode {ep + 1} return {ret:+.1f} | on time {info['on_time']}/{info['n_obligations']} | "
              f"late {info['late']} | fines {info['fines_rwf']:,.0f} RWF | "
              f"{'OWNER CHURNED' if info['churned'] else 'owner still engaged'} ({info['engagement']:.2f})\n")
        totals.append(ret)
        if a.replay:
            from environment.rendering import export_threejs_replay
            path = a.replay if a.episodes == 1 else a.replay.replace(".html", f"_ep{ep + 1}.html")
            print(f"3D replay written to {export_threejs_replay(env.history, path, f'TaxMate replay - {desc}')}")
    print(f"Mean return over {a.episodes} episode(s): {np.mean(totals):+.1f}")
    if render and not a.no_hold and env._renderer is not None:
        print("GUI is holding the final frame - press any key or close the window to exit.")
        env._renderer.hold()
    env.close()


def cmd_train(a):
    algos = ["dqn", "reinforce", "ppo", "a2c"] if a.algo == "all" else [a.algo]
    extra = (["--sweep"] if a.sweep else ["--runs", *map(str, a.runs or [0])]) + ["--jobs", str(a.jobs)]
    if a.frames:
        extra += ["--frames", str(a.frames)]
    for algo in algos:
        print(f"\n######## training {algo.upper()} ########")
        if algo == "dqn":
            from training.dqn_training import main as dqn_main
            dqn_main(extra)
        else:
            from training.pg_training import main as pg_main
            pg_main(["--algo", algo, *extra])


def cmd_analyze(a):
    from training.analyze import main as analyze_main
    analyze_main()


def cmd_evaluate(a):
    from environment.baselines import RandomPolicy, RuleBasedPolicy
    from training.common import evaluate, load_policy
    from training.policy_io import find_best_model

    rows = [("random", RandomPolicy(0)), ("rule_based", RuleBasedPolicy())]
    for algo in ["dqn", "reinforce", "ppo", "a2c"]:
        path, s = find_best_model(algo)
        if path:
            rows.append((f"{algo} ({s['run']})", load_policy(path)[0]))
    print(f"{'policy':<20} {'return':>14} {'compliance':>10} {'fines RWF':>12} {'churn':>6} {'hard return':>12}")
    for name, pol in rows:
        e, h = evaluate(pol, a.episodes), evaluate(pol, a.episodes, profile="hard")
        print(f"{name:<20} {e['mean_return']:>+7.1f} ± {e['std_return']:<4.1f} {e['compliance']:>10.0%} "
              f"{e['fines_rwf']:>12,.0f} {e['churn_rate']:>6.0%} {h['mean_return']:>+12.1f}")


def cmd_recommend(a):
    from training.policy_io import TaxMateAdvisor, find_best_model

    path = a.model or find_best_model(None if a.algo == "best" else a.algo)[0]
    if path is None:
        sys.exit("No trained model yet. Run: uv run main.py train --algo all --sweep")
    advisor = TaxMateAdvisor(path)
    env = TaxMateEnv()
    obs, _ = env.reset(seed=a.seed)
    for _ in range(a.week):
        obs, *_ = env.step(advisor.act(obs))
    print(TaxMateAdvisor.to_json(advisor.recommend(env, obs)))


def build_parser():
    p = argparse.ArgumentParser(description="TaxMate RL summative")
    sub = p.add_subparsers(dest="cmd")
    algos = ["best", "dqn", "reinforce", "ppo", "a2c", "rule_based", "random"]

    pl = sub.add_parser("play", help="run an agent with the GUI and verbose terminal output")
    pl.add_argument("--algo", choices=algos, default="best")
    pl.add_argument("--model", help="path to a .pt model (overrides --algo)")
    pl.add_argument("--episodes", type=int, default=1)
    pl.add_argument("--seed", type=int, default=2027)
    pl.add_argument("--profile", choices=["default", "hard"], default="default")
    pl.add_argument("--fps", type=int, default=2, help="weeks per second in the GUI")
    pl.add_argument("--no-render", action="store_true", help="terminal only")
    pl.add_argument("--no-hold", action="store_true", help="close the GUI as soon as the episode ends")
    pl.add_argument("--replay", default="assets/replay.html", help="three.js replay output ('' to skip)")
    pl.set_defaults(func=cmd_play)

    tr = sub.add_parser("train", help="train agents (TorchRL)")
    tr.add_argument("--algo", choices=["all", "dqn", "reinforce", "ppo", "a2c"], default="all")
    tr.add_argument("--sweep", action="store_true", help="all 10 hyperparameter runs per algorithm")
    tr.add_argument("--runs", type=int, nargs="*")
    tr.add_argument("--frames", type=int, help="override frame budget (quick test)")
    tr.add_argument("--jobs", type=int, default=1)
    tr.set_defaults(func=cmd_train)

    an = sub.add_parser("analyze", help="figures + tables for the report")
    an.set_defaults(func=cmd_analyze)

    ev = sub.add_parser("evaluate", help="compare best agents with baselines")
    ev.add_argument("--episodes", type=int, default=30)
    ev.set_defaults(func=cmd_evaluate)

    rc = sub.add_parser("recommend", help="print the JSON advice payload for one owner/week")
    rc.add_argument("--algo", choices=algos[:5], default="best")
    rc.add_argument("--model")
    rc.add_argument("--seed", type=int, default=1)
    rc.add_argument("--week", type=int, default=10)
    rc.set_defaults(func=cmd_recommend)
    return p


def main(argv=None):
    parser = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["play", *argv]
    a = parser.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
