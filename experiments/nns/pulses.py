"""Closed-loop input-gain pulses on WC1."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from experiments import RUNS
from experiments.shared.critic_targets import EXTENDED
from experiments.shared.policies import INPUT_GAINS, NNS_EXTRA_SEEDS, SEEDS, STEPS

from .plant import PLANT, PULSE_OFF, PULSE_ON, STARTS
from .policies import TRANSFER, TransferPolicy, controllers

RESULTS = RUNS / "nns"
SEED_IDS = (*SEEDS, *NNS_EXTRA_SEEDS)


@torch.inference_mode()
def rollout(actor, gain):
    envs = [copy.copy(PLANT) for _ in STARTS]
    states = np.stack([env.reset(int(start)) for env, start in zip(envs, STARTS)])
    if isinstance(actor, TransferPolicy):
        actor.history = None
    rows = []
    for step in range(STEPS):
        in_pulse = PULSE_ON <= step < PULSE_OFF
        physical_gain = gain if in_pulse else 1.0
        actions = actor(torch.from_numpy(states)).numpy()
        for j, (env, action) in enumerate(zip(envs, actions)):
            previous = env.U[-1]
            command = env.command(action)
            states[j], info = env.advance(command, physical_gain, in_pulse and gain != 1)
            delta = float(np.abs(command - previous).sum())
            error = info["output"] - env.target
            # NNS observations are clipped at +/-0.95, inside the +/-1 constraint.
            assert np.max(np.abs(env.O[-1])) <= 1.0
            rows.append(
                (
                    step + 1,
                    STARTS[j],
                    info["output"],
                    error,
                    delta,
                    -20 * error**2 - 2 * delta,
                    info["residual"],
                    info["bound"],
                    info["command_1"],
                    info["command_2"],
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "step",
            "start",
            "output",
            "error",
            "movement",
            "reward",
            "residual",
            "bound",
            "u1",
            "u2",
        ],
    )


def simulate(**options):
    results = []
    for cohort, method, run, actor in controllers(**options):
        nominal = rollout(actor, 1.0)
        for gain in INPUT_GAINS:
            trial = nominal.copy() if gain == 1 else rollout(actor, gain)
            np.testing.assert_array_equal(
                trial.iloc[: PULSE_ON * len(STARTS)], nominal.iloc[: PULSE_ON * len(STARTS)]
            )
            trial["deviation"] = (trial.output - nominal.output).abs()
            results.append(trial.assign(cohort=cohort, method=method, run=run, gain=gain))
        print(cohort, method, run, flush=True)
    if not results:
        raise ValueError("No policies matched the selection.")
    return pd.concat(results, ignore_index=True)


def summarize(data, out, paired=True):
    split = {
        "pulse": (PULSE_ON + 1, PULSE_OFF),
        "recovery": (PULSE_OFF + 1, STEPS),
        "full": (1, STEPS),
    }
    keys = ["cohort", "method", "gain", "run", "start"]
    trials = []
    for window, (first, last) in split.items():
        block = data[data.step.between(first, last)].copy()
        block["absolute"] = block.error.abs()
        block["squared"] = block.error**2
        frame = block.groupby(keys).agg(
            mae=("absolute", "mean"),
            mse=("squared", "mean"),
            deviation=("deviation", "mean"),
            peak=("deviation", "max"),
            total_movement=("movement", "sum"),
            total_return=("reward", "sum"),
            max_residual=("residual", "max"),
            max_bound=("bound", "max"),
        )
        frame["rmse"] = np.sqrt(frame.pop("mse"))
        trials.append(frame.reset_index().assign(window=window))
    trials = pd.concat(trials, ignore_index=True)
    trials.to_csv(out / "trials.csv", index=False)
    metrics = ["mae", "rmse", "total_return", "deviation", "peak", "total_movement"]
    seeds = trials.groupby(["window", "cohort", "method", "gain", "run"])[metrics].mean()
    seeds.to_csv(out / "run_means.csv")
    stats = seeds.groupby(level=["window", "cohort", "method", "gain"]).agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    stats.to_csv(out / "summary.csv")
    if not paired:
        return
    contrasts = []
    for window in split:
        matched = seeds.loc[window, "matched"]
        for name in matched.index.get_level_values("method").unique().drop("GIRAC"):
            diff = matched.loc["GIRAC"] - matched.loc[name]
            for gain, paired in diff.groupby(level="gain"):
                assert set(paired.index.get_level_values("run")) == set(map(str, SEED_IDS))
                assert len(paired) == len(SEED_IDS) and paired.notna().all().all()
                for metric in metrics:
                    mean = paired[metric].mean()
                    half = paired[metric].sem() * t.ppf(0.975, len(paired) - 1)
                    contrasts.append(
                        dict(
                            window=window,
                            gain=gain,
                            comparator=name,
                            metric=metric,
                            difference=mean,
                            lower=mean - half,
                            upper=mean + half,
                        )
                    )
    pd.DataFrame(contrasts).to_csv(out / "paired.csv", index=False)


def aggregate(out, by_prefix=True):
    runs = pd.read_csv(out / "run_means.csv", dtype={"run": str})
    pulses = runs.query("window == 'pulse' and gain != 1")
    grouped = pulses.groupby(["cohort", "method", "run"])
    assert grouped.size().eq(4).all()
    assert grouped.gain.agg(set).map(lambda g: g == {0.70, 0.85, 1.15, 1.30}).all()
    scores = grouped[["mae", "rmse", "deviation", "total_return", "total_movement"]].mean()
    scores["worst_mae"] = grouped.mae.max()
    summary = scores.groupby(["cohort", "method"]).agg(["mean", "std"])
    summary.columns = ["_".join(name) for name in summary.columns]
    summary.to_csv(out / "four_gains.csv")

    print(summary[["mae_mean", "deviation_mean", "total_return_mean"]].round(5))
    transfer = pulses[pulses.cohort == "archive"].copy()
    if by_prefix and len(transfer):
        # Runs 02 and 05 share the first 75 episodes.
        transfer.loc[(transfer.method == "GIRAC") & (transfer.run == "run_05"), "run"] = "run_02"
        by_prefix = transfer.groupby(["method", "run", "gain"]).deviation.mean()
        by_prefix.groupby(["method", "gain"]).mean().unstack().to_csv(out / "distinct_prefix.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extended", action="store_true", help="Evaluate CHAIN and AQ-TD3 separately."
    )
    parser.add_argument("--method", choices=(*TRANSFER, *EXTENDED))
    parser.add_argument("--cohort", choices=("matched", "archive"))
    parser.add_argument("--run", help="One run ID or seed.")
    parser.add_argument("--policies", type=Path, help="Direct policies directory.")
    parser.add_argument("--transfer", type=Path, help="Transfer policies directory.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    extended = args.extended or args.method in EXTENDED
    subset = any((args.method, args.cohort, args.run, args.policies, args.transfer))
    destination = args.out or RESULTS / ("selection" if subset else "scores")
    if args.extended and args.method and args.method not in EXTENDED:
        parser.error("--extended accepts CHAIN or AQ-TD3")
    for method in EXTENDED if extended and not args.method else [args.method]:
        out = destination / method if extended else destination
        data = simulate(
            method=method,
            cohort=args.cohort,
            extended=extended,
            policies=args.policies,
            transfer=args.transfer,
            run=args.run,
        )
        out.mkdir(exist_ok=True, parents=True)
        data.to_csv(
            out / "traces.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
        summarize(data, out, paired=not subset and not extended)
        aggregate(out, by_prefix=not subset and not extended)


if __name__ == "__main__":
    main()
