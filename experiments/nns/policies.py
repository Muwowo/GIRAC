"""Deterministic inference for the transferred and directly trained policies."""

from collections import deque
from pathlib import Path

import numpy as np
import torch

from experiments.shared.common import data_dir
from experiments.shared.critic_targets import EXTENDED, METHODS
from experiments.shared.policies import MAIN, NNS_EXTRA_SEEDS, SEEDS, load_actor
from girac.agent import Network

from .baselines.common import Actor
from .baselines.gram import GRAMAdaptationModule, GRAMTeacherEncoder
from .baselines.on_policy import ActorCritic, PPOActor
from .baselines.qarl import GaussianActor

DATA = data_dir(1)
TRANSFER = ("GIRAC", "DDPG", "TD3", *METHODS, "PPO", "A2C", "GRAM", "QARL")
VARIANTS = (*METHODS, *EXTENDED)
CURRENT = [9, 10, 11, 23, 18, 19, 24]


def load(module, path):
    module.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return module.eval()


class TransferPolicy:
    def __init__(self, method, folder):
        self.method, self.history = method, None
        if method in VARIANTS:
            self.actor = load(Actor(7, 2), folder)
        elif method == "GIRAC":
            self.actor = load(Network().actor((2, 3, 1), 4), folder / "girac_actor.pt")
        elif method == "GRAM":
            self.actor = load(Actor(7 + 16, 2), folder / "gram_actor.pt")
            with np.load(folder / "gram_history.npz") as log:
                self.adapted = bool(log["adaptation_trained"].item())
            if self.adapted:
                self.context = load(GRAMAdaptationModule(7 * 8, 16), folder / "gram_adaptation.pt")
            else:
                self.context = load(GRAMTeacherEncoder(7 * 8, 16), folder / "gram_teacher.pt")
        elif method == "QARL":
            self.actor = load(GaussianActor(8, 2), folder / "qarl_protagonist_actor.pt")
            with np.load(folder / "qarl_history.npz") as log:
                self.temperature = np.clip(log["temperature_history"][-20:].mean(), 1e-3, 0.2)
        elif method == "A2C":
            self.actor = load(ActorCritic(7, 2), folder / "a2c_actor_critic.pt")
        elif method == "PPO":
            self.actor = load(PPOActor(7, 2), folder / "ppo_actor.pt")
        else:
            self.actor = load(Actor(7, 2), folder / f"{method.lower()}_actor.pt")

    def __call__(self, states):
        if self.method == "GIRAC":
            return self.actor(states)
        current = states[:, CURRENT]
        if self.method == "GRAM":
            if self.history is None:
                self.history = deque([current] * 8, maxlen=8)
            else:
                self.history.append(current)
            sequence = torch.cat(list(self.history), dim=1)
            latent = (
                self.context.mix_latent(sequence, 12.0, 0.20)[0]
                if self.adapted
                else self.context(sequence)
            )
            return self.actor(torch.cat((current, latent), dim=1))
        if self.method == "QARL":
            feature = torch.full_like(current[:, :1], 20.0 * self.temperature)
            return self.actor.deterministic(torch.cat((current, feature), dim=1))
        if self.method in ("A2C", "PPO"):
            return self.actor.deterministic(current)
        return self.actor(current)


def controllers(method=None, cohort=None, extended=False, policies=None, transfer=None, run=None):
    if cohort != "archive":
        for mode in EXTENDED if extended else MAIN:
            name = mode.removesuffix("-encoder")
            if method and name != method:
                continue
            seeds = (*SEEDS, *NNS_EXTRA_SEEDS)
            if policies is not None:
                files = Path(policies).glob(f"policy_case1_{mode}_seed*.pt")
                seeds = sorted(int(path.stem.rsplit("_seed", 1)[1]) for path in files)
            for seed in seeds:
                if run is None or run == str(seed):
                    yield "matched", name, str(seed), load_actor(1, mode, seed, policies)
    if cohort == "matched":
        return
    for name in EXTENDED if extended else TRANSFER:
        if method and method != name:
            continue
        path = Path(transfer or DATA / "transfer") / name
        if name in VARIANTS:
            files = {str(seed): path / f"{name}_{seed}.pt" for seed in SEEDS}
            if transfer is not None:
                files = {f.stem.rsplit("_", 1)[1]: f for f in sorted(path.glob(f"{name}_*.pt"))}
        else:
            files = {p.name: p for p in sorted(path.glob("run_*"))}
            if transfer is None and len(files) != 5:
                raise FileNotFoundError(f"Expected five transfer runs in {path}")
        for key, folder in files.items():
            if run is None or key == run:
                yield "archive", name, key, TransferPolicy(name, folder)
