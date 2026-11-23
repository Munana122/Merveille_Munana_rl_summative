"""Policy-gradient methods trained with TorchRL: REINFORCE, PPO and A2C.

    uv run python -m training.pg_training --algo ppo --sweep --jobs 4
    uv run python -m training.pg_training --algo all --sweep --jobs 4
    uv run python -m training.pg_training --algo reinforce --runs 0 --frames 20000
"""

from __future__ import annotations

import argparse
import math

import torch
from torch.distributions import Categorical

from training.common import (RunLogger, build_mlp, compat_kwargs, exploration, finish_run, make_torchrl_env,
                             run_sweep, set_seed)
from training.sweeps import A2C_CONFIGS, PPO_CONFIGS, REINFORCE_CONFIGS


def _actor_critic(env, cfg, critic: bool = True):
    from tensordict.nn import TensorDictModule
    from torchrl.modules import ProbabilisticActor, ValueOperator

    obs_dim = env.observation_spec["observation"].shape[-1]
    n_actions = env.action_spec.space.n
    policy_net = build_mlp(obs_dim, n_actions, cfg["hidden"], cfg["activation"])
    actor = ProbabilisticActor(
        TensorDictModule(policy_net, in_keys=["observation"], out_keys=["logits"]),
        in_keys=["logits"], out_keys=["action"], spec=env.action_spec,
        distribution_class=Categorical, return_log_prob=True)
    value = None
    if critic:
        value = ValueOperator(build_mlp(obs_dim, 1, cfg["hidden"], cfg["activation"]), in_keys=["observation"])
    return policy_net, actor, value


def _entropy(policy_net, obs) -> float:
    with torch.no_grad():
        return Categorical(logits=policy_net(obs)).entropy().mean().item()


def _episode_returns(data):
    done = data["next", "done"].squeeze(-1)
    return data["next", "episode_reward"].squeeze(-1)[done].tolist()


# --------------------------------------------------------------------------- REINFORCE
def train_reinforce(cfg: dict) -> dict:
    """Monte-Carlo policy gradient. TorchRL provides the env, actor and rollouts;
    the REINFORCE objective is written out explicitly so the estimator is transparent."""
    torch.set_num_threads(1)
    set_seed(cfg["seed"])
    env = make_torchrl_env(cfg["seed"])
    policy_net, actor, _ = _actor_critic(env, cfg, critic=False)
    optim = torch.optim.Adam(policy_net.parameters(), lr=cfg["lr"])
    logger = RunLogger("reinforce", cfg["name"])
    frames = 0
    while frames < cfg["total_frames"]:
        obs, acts, rets, ep_returns = [], [], [], []
        with exploration("random"), torch.no_grad():
            for _ in range(cfg["episodes_per_batch"]):
                td = env.rollout(max_steps=60, policy=actor, break_when_any_done=True)
                r = td["next", "reward"].squeeze(-1)
                g, G = 0.0, torch.zeros_like(r)
                for t in reversed(range(r.shape[0])):
                    g = r[t] + cfg["gamma"] * g
                    G[t] = g
                obs.append(td["observation"])
                acts.append(td["action"])
                rets.append(G)
                ep_returns.append(r.sum().item())
                frames += r.shape[0]
        obs, acts, G = torch.cat(obs), torch.cat(acts), torch.cat(rets)
        adv = G - G.mean() if cfg["baseline"] == "mean" else G
        if cfg["normalize_returns"]:
            adv = adv / (G.std() + 1e-8)
        dist = Categorical(logits=policy_net(obs))
        entropy = dist.entropy().mean()
        loss = -(dist.log_prob(acts) * adv).mean() - cfg["entropy_coef"] * entropy
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), cfg["max_grad_norm"])
        optim.step()
        logger.add_episodes(ep_returns)
        logger.log(frames=frames, episodes=len(logger.episodes), ep_reward_mean=sum(ep_returns) / len(ep_returns),
                   loss=loss.item(), entropy=entropy.item())
    return finish_run("reinforce", cfg["name"], policy_net, "policy", cfg, logger, subdir="pg")


# --------------------------------------------------------------------------- PPO
def train_ppo(cfg: dict) -> dict:
    from torchrl.collectors import SyncDataCollector
    from torchrl.data import LazyTensorStorage, ReplayBuffer
    from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
    from torchrl.objectives import ClipPPOLoss
    from torchrl.objectives.value import GAE

    torch.set_num_threads(1)
    set_seed(cfg["seed"])
    env = make_torchrl_env(cfg["seed"])
    policy_net, actor, critic = _actor_critic(env, cfg)
    collector = SyncDataCollector(env, actor, frames_per_batch=cfg["frames_per_batch"],
                                  total_frames=cfg["total_frames"])
    advantage = GAE(gamma=cfg["gamma"], lmbda=cfg["lmbda"], value_network=critic, average_gae=True)
    loss_fn = ClipPPOLoss(actor, critic, **compat_kwargs(
        ClipPPOLoss, clip_epsilon=cfg["clip_epsilon"], entropy_bonus=True, entropy_coef=cfg["entropy_coef"],
        critic_coef=cfg["critic_coef"], loss_critic_type=cfg["loss_critic_type"], normalize_advantage=False))
    optim = torch.optim.Adam(loss_fn.parameters(), lr=cfg["lr"])
    logger = RunLogger("ppo", cfg["name"])
    frames = 0
    for data in collector:
        frames += data.numel()
        ep_returns = _episode_returns(data)
        logger.add_episodes(ep_returns)
        stats = {"loss_objective": [], "loss_critic": [], "loss_entropy": []}
        for _ in range(cfg["epochs"]):
            with torch.no_grad():
                advantage(data)
            rb = ReplayBuffer(storage=LazyTensorStorage(data.numel()), sampler=SamplerWithoutReplacement(),
                              batch_size=cfg["minibatch_size"])
            rb.extend(data.reshape(-1))
            for _ in range(max(1, data.numel() // cfg["minibatch_size"])):
                out = loss_fn(rb.sample())
                loss = sum(v for k, v in out.items() if k.startswith("loss_"))
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), cfg["max_grad_norm"])
                optim.step()
                for k in stats:
                    if k in out.keys():
                        stats[k].append(out[k].item())
        collector.update_policy_weights_()
        logger.log(frames=frames, episodes=len(logger.episodes),
                   ep_reward_mean=(sum(ep_returns) / len(ep_returns)) if ep_returns else math.nan,
                   policy_loss=_mean(stats["loss_objective"]), value_loss=_mean(stats["loss_critic"]),
                   entropy=_entropy(policy_net, data["observation"]))
    collector.shutdown()
    return finish_run("ppo", cfg["name"], policy_net, "policy", cfg, logger, subdir="pg")


# --------------------------------------------------------------------------- A2C
def train_a2c(cfg: dict) -> dict:
    from torchrl.collectors import SyncDataCollector
    from torchrl.objectives import A2CLoss
    from torchrl.objectives.value import GAE

    torch.set_num_threads(1)
    set_seed(cfg["seed"])
    env = make_torchrl_env(cfg["seed"])
    policy_net, actor, critic = _actor_critic(env, cfg)
    collector = SyncDataCollector(env, actor, frames_per_batch=cfg["frames_per_batch"],
                                  total_frames=cfg["total_frames"])
    advantage = GAE(gamma=cfg["gamma"], lmbda=cfg["lmbda"], value_network=critic, average_gae=True)
    loss_fn = A2CLoss(actor, critic, **compat_kwargs(
        A2CLoss, entropy_bonus=True, entropy_coef=cfg["entropy_coef"], critic_coef=cfg["critic_coef"],
        loss_critic_type=cfg["loss_critic_type"]))
    optim = torch.optim.Adam(loss_fn.parameters(), lr=cfg["lr"])
    logger = RunLogger("a2c", cfg["name"])
    frames = 0
    for data in collector:
        frames += data.numel()
        ep_returns = _episode_returns(data)
        logger.add_episodes(ep_returns)
        with torch.no_grad():
            advantage(data)
        out = loss_fn(data.reshape(-1))
        loss = sum(v for k, v in out.items() if k.startswith("loss_"))
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), cfg["max_grad_norm"])
        optim.step()
        collector.update_policy_weights_()
        logger.log(frames=frames, episodes=len(logger.episodes),
                   ep_reward_mean=(sum(ep_returns) / len(ep_returns)) if ep_returns else math.nan,
                   policy_loss=out["loss_objective"].item(), value_loss=out["loss_critic"].item(),
                   entropy=_entropy(policy_net, data["observation"]))
    collector.shutdown()
    return finish_run("a2c", cfg["name"], policy_net, "policy", cfg, logger, subdir="pg")


def _mean(xs):
    return sum(xs) / len(xs) if xs else math.nan


TRAINERS = {"reinforce": (train_reinforce, REINFORCE_CONFIGS), "ppo": (train_ppo, PPO_CONFIGS),
            "a2c": (train_a2c, A2C_CONFIGS)}


def main(argv=None):
    p = argparse.ArgumentParser(description="Train policy-gradient agents on TaxMateEnv")
    p.add_argument("--algo", choices=["reinforce", "ppo", "a2c", "all"], default="ppo")
    p.add_argument("--sweep", action="store_true", help="run all 10 configs")
    p.add_argument("--runs", type=int, nargs="*", help="indices of configs to run (default: 0)")
    p.add_argument("--frames", type=int, help="override total frames (quick tests)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes")
    a = p.parse_args(argv)
    algos = list(TRAINERS) if a.algo == "all" else [a.algo]
    results = []
    for algo in algos:
        fn, configs = TRAINERS[algo]
        configs = [dict(c) for c in configs]
        if a.frames:
            for c in configs:
                c["total_frames"] = a.frames
        only = None if a.sweep else (a.runs or [0])
        results += run_sweep(fn, configs, jobs=a.jobs, only=only)
    return results


if __name__ == "__main__":
    main()
