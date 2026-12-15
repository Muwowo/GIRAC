"""Paired GIRAC training with a scheduled or zero perturbation radius."""

import argparse
import copy
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from experiments.shared.common import dimensions, seed_all
from experiments.shared.environments import ControlEnv
from experiments.shared.policies import SEEDS
from experiments.shared.train_matched import MatchedAgent, episode
from girac.agent import Network

from . import DATA, RUNS
from .evaluate import run
from .models import WINDOW


def fit(seed, models, folder):
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    rng = np.random.default_rng(seed)
    env = ControlEnv(2, models=models)
    agent = MatchedAgent(2, env, "GIRAC")
    prefix = [episode(agent, env, rng, ep)["reward"] for ep in range(75)]
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    history = {}
    for name, radius in (("Full", 0.25), ("Zero", 0.0)):
        branch, branch_env, branch_rng = copy.deepcopy((agent, env, rng))
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        branch.training = replace(branch.training, epsilon_max=radius)
        history[name] = prefix + [
            episode(branch, branch_env, branch_rng, ep)["reward"] for ep in range(75, 100)
        ]
        torch.save(branch.actor.state_dict(), folder / f"{name}_{seed}.pt")
        print(f"Seed {seed}, {name}: last return {history[name][-1]:.3f}", flush=True)
    pd.DataFrame(history).to_csv(folder / f"history_{seed}.csv", index=False)


def compare(policies, models, out, check):
    actors = {}
    for seed in SEEDS:
        history = pd.read_csv(policies / f"history_{seed}.csv")
        np.testing.assert_array_equal(history.Full[:75], history.Zero[:75])
        for name in ("Full", "Zero"):
            actor = Network().actor(dimensions(2), WINDOW)
            weights = torch.load(
                policies / f"{name}_{seed}.pt", map_location="cpu", weights_only=True
            )
            actor.load_state_dict(weights)
            actors[name, seed] = actor.eval()

    (out / "paired_training").mkdir(parents=True, exist_ok=True)
    records = []
    for wc in (1, 2):
        trials, levels = run(wc, actors, models, command_dtype=np.float32)
        path = f"wc{wc}_outputs_paired.npz"
        if check:
            with np.load(DATA / "results" / path) as reference:
                np.testing.assert_allclose(levels, reference["level"], atol=1e-6)
        np.savez_compressed(out / path, level=levels)
        records.append(trials)
    out = out / "paired_training"
    data = pd.concat(records, ignore_index=True)
    data.to_csv(out / "trials.csv", index=False)
    columns = ["mae", "deviation", "travel", "return", "recovery"]
    groups = ["method", "seed", "wc", "model", "gain"]
    means = data.query("gain != 1").groupby(groups)[columns].mean()
    per_seed = means.groupby(["method", "seed"]).mean()
    per_seed.to_csv(out / "seeds.csv")
    delta = per_seed.loc["Full"] - per_seed.loc["Zero"]
    d = t.ppf(0.975, len(delta) - 1) * delta.sem()
    m = delta.mean()
    summary = per_seed.groupby("method").mean().T.assign(difference=m, low=m - d, high=m + d)
    summary.to_csv(out / "summary.csv")
    if check:
        original = pd.read_csv(DATA / "results/paired_training/trials.csv")
        pd.testing.assert_frame_equal(
            data, original, check_dtype=False, check_exact=False, rtol=1e-5, atol=1e-6
        )
    print(summary.round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Fit both branches for one seed")
    parser.add_argument("--models", type=Path, default=DATA / "models")
    parser.add_argument("--policies", type=Path, help="Evaluate a directory of refitted pairs")
    parser.add_argument("--out", type=Path, default=RUNS / "results")
    parser.add_argument(
        "--check", action="store_true", help="Compare replays with the reference pairs"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.seed is None:
        compare(
            args.policies or DATA / "results/paired_training", args.models, args.out, args.check
        )
    else:
        if args.check or args.policies:
            parser.error("--check and --policies require evaluation mode. Omit --seed.")
        fit(args.seed, args.models, args.out / "paired_training")
