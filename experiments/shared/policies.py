"""Run identifiers and frozen deterministic policies."""

from pathlib import Path

import numpy as np

from girac.agent import Network

from .common import SPECS, data_dir, dimensions, load_weights, split_bounds
from .critic_targets import METHODS as NEW

SEEDS = (17, 117, 217, 317, 417)
NNS_EXTRA_SEEDS = (517, 617, 717)
MODEL_SEEDS = SEEDS[:3]
INPUT_GAINS = (0.70, 0.85, 1.00, 1.15, 1.30)
STEPS = 200
METHODS = ("GIRAC", "DDPG-encoder", "TD3-encoder", "PPO-encoder", "A2C-encoder")
MAIN = (*METHODS[:3], *NEW, *METHODS[3:])


def starts_for(env):
    bounds = split_bounds(len(env.a))
    i = {"train": 0, "val": 1, "test": 2}[env.split]
    start, end = bounds[i : i + 2]
    return np.linspace(start + env.L, end - 1, 5, dtype=int)


def checkpoint(case, mode, seed, policies=None):
    folder = Path(policies) if policies is not None else data_dir(case) / "policies"
    return folder / f"policy_case{case}_{mode}_seed{seed}.pt"


def load_actor(case, mode, seed, policies=None):
    path = checkpoint(case, mode, seed, policies)
    actor = Network().actor(dimensions(case), SPECS[case]["L"])
    actor.load_state_dict(load_weights(path, case))
    return actor.eval()
