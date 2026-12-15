"""Train one policy on the WC1 GRU simulator."""

import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.shared.common import ROOT, raw_frame, seed_all
from experiments.shared.critic_targets import EXTENDED
from girac.agent import GIRAC
from girac.config import Config
from girac.device import cpu_state_dict, select_device
from girac.experiment import train_policy
from girac.simulation import Environment
from girac.surrogate import Surrogate, fit_surrogate

from .baselines.deterministic import DDPGAgent, TD3Agent
from .baselines.gram import GRAMAgent
from .baselines.on_policy import A2CAgent, PPOAgent
from .baselines.qarl import QARLAgent
from .policies import CURRENT, DATA, TRANSFER, VARIANTS

SETTINGS = {
    "PPO": dict(
        lr=3e-4,
        gae_lambda=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        n_update_epochs=10,
        mini_batch_size=64,
        max_grad_norm=0.5,
    ),
    "A2C": dict(lr=7e-4, n_steps=20, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, n_envs=4),
    "GRAM": dict(
        lr_context=3e-4,
        lr_adapt=3e-4,
        context_hidden_size=256,
        adapt_hidden_size=256,
        latent_dim=16,
        history_len=8,
        adaptation_updates=400,
        adapt_noise_std=0.05,
        uncertainty_margin=0.05,
        uncertainty_scale=12.0,
        uncertainty_thresh=0.2,
        adapt_latent_coef=1.0,
        adapt_action_coef=1.0,
        adapt_uncertainty_coef=0.2,
        adapt_anchor_coef=0.1,
    ),
    "QARL": dict(
        lr_actor_adv=1e-4,
        lr_critic_adv=1e-3,
        lr_beta=3e-4,
        auto_beta=True,
        adversary_scale=0.35,
        initial_gamma_k=50.0,
        target_gamma_k=1.0,
        gamma_rate=1000.0,
        curriculum_step_k=4.0,
        curriculum_recovery_k=2.0,
        curriculum_kl_step=0.15,
        performance_lower_bound=-80.0,
        adv_temp_min=1e-3,
        adv_temp_max=0.2,
        temp_feature_scale=20.0,
    ),
}
BASELINES = {
    "DDPG": DDPGAgent,
    "TD3": TD3Agent,
    "PPO": PPOAgent,
    "A2C": A2CAgent,
    "QARL": QARLAgent,
    "GRAM": GRAMAgent,
}


class CurrentStateEnv(Environment):
    state_dim, action_dim = 7, 2

    def state(self):
        return super().state()[CURRENT]

    def reset(self):
        return super().reset(np.random.randint(self.config.window, len(self.series) - 1))

    def step(self, action, adversary=None):
        if adversary is not None:
            action = np.clip(action, -1, 1) + SETTINGS["QARL"]["adversary_scale"] * np.clip(
                adversary, -1, 1
            )
        state, reward, done, info = super().step(action)
        return state, reward, done, {"y_error": np.abs(info["error"])}


def settings(method, seed, device, directory, episodes):
    prefix = method.lower()
    return dict(
        method=method,
        seed=seed,
        device=device,
        train_episodes=episodes,
        episode_length=200,
        lr_actor=1e-4,
        lr_critic=1e-3,
        gamma=0.99,
        tau=0.005,
        buffer_size=100000,
        batch_size=128,
        hidden_size_policy=256,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_delay=2,
        exploration_noise=0.3,
        exploration_decay=0.995,
        min_exploration=0.01,
        start_train_steps=2000,
        actor_save=directory / ("a2c_actor_critic.pt" if method == "A2C" else f"{prefix}_actor.pt"),
        critic_save=directory / f"{prefix}_critic.pt",
        history_save=directory / f"{prefix}_history.npz",
        teacher_save=directory / "gram_teacher.pt",
        adapt_save=directory / "gram_adaptation.pt",
        pro_actor_save=directory / "qarl_protagonist_actor.pt",
        adv_actor_save=directory / "qarl_adversary_actor.pt",
        pro_critic_save=directory / "qarl_protagonist_critic.pt",
        adv_critic_save=directory / "qarl_adversary_critic.pt",
        **SETTINGS.get(method, {}),
    )


def train(method, seed, run_id, device, episodes, simulator, refit, out, epsilon_max=0.25):
    device = select_device(device)
    torch.set_num_threads(1)
    cfg = Config.load(ROOT / "configs/nns_reported.json")
    cfg = replace(cfg, training=replace(cfg.training, episodes=episodes, epsilon_max=epsilon_max))
    source = raw_frame(1, 1).to_numpy()
    if refit:
        model, trace = fit_surrogate(cfg, source, None, device)
        out.mkdir(exist_ok=True, parents=True)
        torch.save(
            {"otm": cpu_state_dict(model.otm), "ssm": cpu_state_dict(model.ssm)}, out / "wc1.pt"
        )
        pd.DataFrame(trace).to_csv(out / "simulator.csv", index=False)
    else:
        model = Surrogate.create(cfg.dimensions, device)
        model.load_weights(torch.load(simulator, map_location="cpu", weights_only=True))

    if seed is None:
        seed = (17 if method == "GIRAC" or method in VARIANTS else 42) + 100 * run_id
    seed_all(seed)
    directory = out / method
    if method not in VARIANTS:
        directory = directory / f"run_{run_id:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"{method} seed={seed} device={device} directory={directory}", flush=True)
    if method == "GIRAC":
        env = Environment(cfg, cfg.conditions[0], source, model)
        agent = GIRAC(cfg.dimensions, cfg.window, cfg.network, cfg.training, device)
        trace = pd.DataFrame(train_policy(cfg, agent, env, seed))
        torch.save(cpu_state_dict(agent.actor), directory / "girac_actor.pt")
        torch.save(cpu_state_dict(agent.nominal), directory / "girac_critic_nom.pt")
        torch.save(cpu_state_dict(agent.robust), directory / "girac_critic_rob.pt")
        np.savez(
            directory / "girac_history.npz",
            episode_rewards=trace["return"],
            episode_y_errors=trace.mae,
            episode_eps=trace.epsilon,
            episode_robust_weight=trace.alpha,
        )
        trace.to_csv(directory / "training.csv", index=False)
        return

    params = settings(method, seed, device, directory, episodes)
    env = CurrentStateEnv(cfg, cfg.conditions[0], source, model)
    if method == "A2C":
        env = [copy(env) for _ in range(params["n_envs"])]
    agent = BASELINES.get(method, TD3Agent)(params, env)
    agent.train()
    if method in VARIANTS:
        torch.save(cpu_state_dict(agent.actor), directory / f"{method}_{seed}.pt")
        pd.DataFrame({"reward": agent.episode_rewards, "mae": agent.episode_y_errors}).to_csv(
            directory / f"{method}_{seed}.csv", index=False
        )
    else:
        agent.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=(*TRANSFER, *EXTENDED), default="GIRAC")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument(
        "--epsilon-max",
        type=float,
        choices=(0.2, 0.25),
        default=0.25,
        help="GIRAC radius after 75 nominal episodes.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--episodes", type=int, default=100)
    simulator = parser.add_mutually_exclusive_group()
    simulator.add_argument("--simulator", type=Path, default=DATA / "simulator/wc1.pt")
    simulator.add_argument(
        "--refit", action="store_true", help="Fit both GRUs on WC1 before training."
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs/nns/transfer")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error("Choose 1–100 episodes.")
    if args.run_id < 0:
        parser.error("Use a nonnegative run ID.")
    train(**vars(args))


if __name__ == "__main__":
    main()
