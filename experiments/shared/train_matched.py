"""Train a policy on the NNS equations or the WC1 steam cascade."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments import RUNS
from girac.agent import GIRAC, Network, Training, optimize
from girac.device import cpu_state_dict, select_device

from .common import SPECS, dimensions, seed_all
from .critic_targets import EXTENDED, target_value, value_loss
from .environments import ControlEnv
from .on_policy import OnPolicyAgent
from .policies import MAIN, checkpoint

ZERO = "GIRAC-clean-target"
ON_POLICY = ("PPO-encoder", "A2C-encoder")
MODES = (*MAIN, *EXTENDED, ZERO)


class MatchedAgent(GIRAC):
    def __init__(self, case, env, mode, device="cpu"):
        if mode not in MODES or mode in ON_POLICY:
            raise ValueError(mode)
        training = Training(epsilon_max=0.0) if mode == ZERO else Training()
        super().__init__(dimensions(case), env.L, Network(), training, device)
        self.mode = mode
        self.updates = 0
        if mode == "CHAIN":
            self.previous = copy.deepcopy(self.actor).requires_grad_(False)

    def update(self, episode):
        if self.mode in ("GIRAC", ZERO):
            return super().update(episode)

        cfg = self.training
        count = (cfg.episodes * cfg.horizon - cfg.warmup_steps) // cfg.update_every + 1
        delayed = self.mode != "DDPG-encoder"
        states, actions, reward, successor, done = self.sample_batch()
        with torch.no_grad():
            action = self.target_actor(successor)
            if delayed:
                noise = (torch.randn_like(action) * 0.2).clamp(-0.5, 0.5)
                action = (action + noise).clamp(-1, 1)
            q = self.target_nominal(successor, action)
            if delayed:
                second = self.target_robust(successor, action)
                q = target_value(self.mode, q, second, self.updates, count)
            target = reward[:, None] + cfg.gamma * (1 - done[:, None]) * q

        for critic, opt in (
            (self.nominal, self.nominal_optimizer),
            (self.robust, self.robust_optimizer),
        ):
            loss = value_loss(critic(states, actions), target, self.mode, self.updates, count)
            optimize(opt, loss)
        self.updates += 1
        if delayed and self.updates % 2:
            return
        loss = -self.nominal(states, self.actor(states)).mean()
        if self.mode == "CHAIN":
            ref = self.sample_batch()[0]
            loss = loss + F.mse_loss(self.actor(ref), self.previous(ref))
            self.previous.load_state_dict(self.actor.state_dict())
        optimize(self.actor_optimizer, loss)
        self.soft_update()


def episode(agent, env, rng, ep):
    state = env.reset(rng)
    rollout, errors, rewards = [], [], []
    on_policy = isinstance(agent, OnPolicyAgent)
    for i in range(env.horizon):
        if on_policy:
            action, latent, value, logp = agent.sample(state)
        else:
            action = agent.action(state)
        successor, reward, done, info = env.step(action)
        if not info["finite"]:
            raise FloatingPointError(f"Nonfinite transition at episode {ep + 1}, step {i + 1}")
        if on_policy:
            rollout.append((state, latent, reward, value, logp))
            if len(rollout) == agent.rollout or done:
                agent.update(rollout, successor, done)
                rollout.clear()
        else:
            cfg = agent.training
            agent.replay.append((state, action, reward, successor, float(done)))
            step = ep * env.horizon + i + 1
            if step >= cfg.warmup_steps and step % cfg.update_every == 0:
                agent.update(ep)
        state = successor
        rewards.append(reward)
        errors.append(abs(info["error"]))
    if not on_policy:
        agent.noise = max(agent.noise * cfg.noise_decay, cfg.noise_floor)
    epsilon, alpha = agent.training.schedule(ep) if agent.mode in ("GIRAC", ZERO) else (0.0, 0.0)
    return dict(
        episode=ep + 1, reward=sum(rewards), mae=np.mean(errors), epsilon=epsilon, alpha=alpha
    )


def train(case, seed, mode, episodes=100, *, device="auto", models=None, policies=None):
    device = select_device(device)
    torch.set_num_threads(1)
    seed_all(seed)
    rng = np.random.default_rng(seed)
    env = ControlEnv(case, models=models)
    if mode in ON_POLICY:
        agent = OnPolicyAgent(case, mode, device)
    else:
        agent = MatchedAgent(case, env, mode, device)
    history = []
    for ep in range(episodes):
        row = episode(agent, env, rng, ep)
        history.append(row)
        if (ep + 1) % 25 == 0 or ep + 1 == episodes:
            print(
                f"{mode} {seed} {device} {ep + 1}/{episodes} return={row['reward']:.3f}", flush=True
            )
    if policies is None:
        policies = RUNS / SPECS[case]["name"] / "policies"
    path = checkpoint(case, mode, seed, policies)
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(cpu_state_dict(agent.actor), path)
    pd.DataFrame(history).to_csv(
        path.with_name(f"training_case{case}_{mode}_seed{seed}.csv"), index=False
    )
    return agent


def main():
    cases = {spec["name"]: case for case, spec in SPECS.items()}
    modes = {mode.removesuffix("-encoder"): mode for mode in MODES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=(*cases, "1", "2"), required=True, help="1: NNS, 2: steam"
    )
    parser.add_argument(
        "--mode", type=lambda mode: mode.removesuffix("-encoder"), choices=modes, default="GIRAC"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cuda:0", "mps", "cpu"), default="auto")
    parser.add_argument("--models", type=Path, help="Steam cascade directory")
    parser.add_argument("--policies", type=Path, help="Output directory for actors and histories")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error("Use 1 to 100 episodes of the fixed training schedule.")
    args.case = cases[args.case] if args.case in cases else int(args.case)
    args.mode = modes[args.mode]
    train(**vars(args))


if __name__ == "__main__":
    main()
