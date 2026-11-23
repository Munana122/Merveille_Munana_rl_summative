"""Value-based method: Deep Q-Network trained with TorchRL.

    uv run python -m training.dqn_training --sweep            # all 10 runs
    uv run python -m training.dqn_training --runs 0 3 --jobs 2
    uv run python -m training.dqn_training --frames 20000     # quick test
"""

from __future__ import annotations

import argparse
import math

import torch

from training.common import RunLogger, build_mlp, finish_run, make_torchrl_env, run_sweep, set_seed
from training.sweeps import DQN_CONFIGS


def train_dqn(cfg: dict) -> dict:
    from tensordict.nn import TensorDictSequential
    from torchrl.collectors import SyncDataCollector
    from torchrl.data import LazyTensorStorage, ReplayBuffer
    from torchrl.modules import EGreedyModule, QValueActor
    from torchrl.objectives import DQNLoss, HardUpdate, SoftUpdate

    torch.set_num_threads(1)
    set_seed(cfg["seed"])
    env = make_torchrl_env(cfg["seed"])
    obs_dim = env.observation_spec["observation"].shape[-1]
    n_actions = env.action_spec.space.n

    q_net = build_mlp(obs_dim, n_actions, cfg["hidden"], cfg["activation"])
    actor = QValueActor(q_net, in_keys=["observation"], spec=env.action_spec)
    explore_frames = int(cfg["eps_decay_frac"] * cfg["total_frames"])
    egreedy = EGreedyModule(spec=env.action_spec, eps_init=cfg["eps_start"], eps_end=cfg["eps_end"],
                            annealing_num_steps=explore_frames)
    policy = TensorDictSequential(actor, egreedy)

    # Warm-up is handled by epsilon=1.0 at the start; gradient updates begin once the
    # buffer holds `init_random_frames` transitions (keeps buffer keys consistent).
    collector = SyncDataCollector(env, policy, frames_per_batch=cfg["frames_per_batch"],
                                  total_frames=cfg["total_frames"])
    rb = ReplayBuffer(storage=LazyTensorStorage(cfg["buffer_size"]), batch_size=cfg["batch_size"])

    loss_fn = DQNLoss(actor, loss_function=cfg["loss"], delay_value=True, double_dqn=cfg["double_dqn"],
                      action_space=env.action_spec)
    loss_fn.make_value_estimator(gamma=cfg["gamma"])
    if cfg["target_update"] == "soft":
        updater = SoftUpdate(loss_fn, tau=cfg["tau"])
    else:
        updater = HardUpdate(loss_fn, value_network_update_interval=cfg["target_interval"])
    if hasattr(updater, "init_"):
        updater.init_()
    optim = torch.optim.Adam(loss_fn.parameters(), lr=cfg["lr"])

    logger = RunLogger("dqn", cfg["name"])
    frames = 0
    for data in collector:
        frames += data.numel()
        rb.extend(data.reshape(-1))
        egreedy.step(data.numel())
        done = data["next", "done"].squeeze(-1)
        ep_returns = data["next", "episode_reward"].squeeze(-1)[done].tolist()
        logger.add_episodes(ep_returns)

        losses, qvals = [], []
        if len(rb) >= cfg["init_random_frames"]:
            for _ in range(cfg["updates_per_batch"]):
                sample = rb.sample()
                out = loss_fn(sample)
                optim.zero_grad()
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), cfg["max_grad_norm"])
                optim.step()
                updater.step()
                losses.append(out["loss"].item())
                qvals.append(sample["chosen_action_value"].mean().item() if "chosen_action_value" in sample.keys() else math.nan)
        collector.update_policy_weights_()
        logger.log(frames=frames, episodes=len(logger.episodes),
                   ep_reward_mean=(sum(ep_returns) / len(ep_returns)) if ep_returns else math.nan,
                   loss=(sum(losses) / len(losses)) if losses else math.nan,
                   q_value=(sum(qvals) / len(qvals)) if qvals else math.nan,
                   epsilon=float(egreedy.eps.item() if torch.is_tensor(egreedy.eps) else egreedy.eps))
    collector.shutdown()
    return finish_run("dqn", cfg["name"], q_net, "q", cfg, logger, subdir="dqn")


def main(argv=None):
    p = argparse.ArgumentParser(description="Train DQN on TaxMateEnv")
    p.add_argument("--sweep", action="store_true", help="run all 10 configs")
    p.add_argument("--runs", type=int, nargs="*", help="indices of configs to run (default: 0)")
    p.add_argument("--frames", type=int, help="override total frames (quick tests)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes")
    a = p.parse_args(argv)
    configs = [dict(c) for c in DQN_CONFIGS]
    if a.frames:
        for c in configs:
            c["total_frames"] = a.frames
            c["init_random_frames"] = min(c["init_random_frames"], a.frames // 5)
    only = None if a.sweep else (a.runs or [0])
    return run_sweep(train_dqn, configs, jobs=a.jobs, only=only)


if __name__ == "__main__":
    main()
