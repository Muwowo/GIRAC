"""Paired direct-training ablation at zero and positive PGD radius."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.shared.policies import INPUT_GAINS, SEEDS, load_actor

from .plant import PULSE_OFF, PULSE_ON, STARTS
from .policies import DATA
from .pulses import RESULTS, rollout


def compare(policies, seeds=SEEDS):
    if (policies / "training.csv").is_file():
        training = pd.read_csv(policies / "training.csv")
    else:
        training = pd.concat(
            [
                pd.read_csv(policies / f"training_case1_{mode}_seed{seed}.csv").assign(
                    method=mode, seed=seed
                )
                for seed in seeds
                for mode in ("GIRAC", "GIRAC-clean-target")
            ],
            ignore_index=True,
        )
    early = training.query("episode <= 75")
    metrics = ["reward", "mae"]
    rows = []
    for seed in seeds:
        pair = early[early.seed == seed].set_index(["method", "episode"]).sort_index()[metrics]
        np.testing.assert_array_equal(pair.loc["GIRAC"], pair.loc["GIRAC-clean-target"])
        for mode, label in (("GIRAC", "GIRAC"), ("GIRAC-clean-target", "Zero")):
            actor = load_actor(1, mode, seed, policies)
            reference = rollout(actor, 1.0)
            for gain in INPUT_GAINS:
                if gain == 1:
                    continue
                trial = rollout(actor, gain)
                pulse = trial.step.between(PULSE_ON + 1, PULSE_OFF)
                rows.append(
                    dict(
                        method=label,
                        seed=seed,
                        gain=gain,
                        mae=trial.error[pulse].abs().mean(),
                        travel=trial.movement[pulse].sum() / len(STARTS),
                        deviation=(trial.output - reference.output)[pulse].abs().mean(),
                    )
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "scores")
    parser.add_argument("--policies", type=Path, default=DATA / "policies")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    scores = compare(args.policies, args.seeds)
    scores.to_csv(args.out / "ablation.csv", index=False)
    print(scores.groupby("method")[["mae", "deviation", "travel"]].mean())


if __name__ == "__main__":
    main()
