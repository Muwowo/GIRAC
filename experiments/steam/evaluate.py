"""Fuel and air gain pulses with recorded inner-loop reference and load."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from experiments.shared.common import data, parts, split_bounds
from experiments.shared.critic_targets import EXTENDED
from experiments.shared.policies import (
    INPUT_GAINS,
    METHODS,
    MODEL_SEEDS,
    NEW,
    SEEDS,
    STEPS,
    load_actor,
)

from . import DATA, RUNS
from .models import WINDOW, append, load_models

RATE = 0.1
TARGET = 0.5
PULSE = slice(50, 150)
METRICS = ["mae", "rmse", "travel", "return", "recovery", "deviation"]


@torch.inference_mode()
def run(wc, actors, models, command_dtype=np.float64):
    record = data(2, wc)
    test = split_bounds(len(record))[2]
    starts = np.linspace(test + WINDOW, len(record) - STEPS, 5, dtype=int)
    predictors = load_models(wc, models)
    tags = [
        (m, s, fit, gain, start)
        for m, s in actors
        for fit in predictors
        for gain in INPUT_GAINS
        for start in starts
    ]
    trials = pd.DataFrame(tags, columns=["method", "seed", "fit", "gain", "start"])
    trials["wc"] = wc
    trials["model"] = np.where(trials.fit < 0, "Linear", "GRU")
    idx = trials.start.to_numpy()
    u, o, y = parts(record[idx[:, None] + np.arange(-WINDOW, 0)], 2)
    u[:, :, :2] = np.clip(u[:, :, :2], 0, 1)
    trim = u[:, -1, :2].copy()
    v = u.copy()
    gains = trials.gain.to_numpy()[:, None]
    per_actor = len(predictors) * len(INPUT_GAINS) * len(starts)
    output, travel, outside = [], [], []
    for step in range(STEPS):
        requests = []
        for j, actor in enumerate(actors.values()):
            rows = slice(j * per_actor, (j + 1) * per_actor)
            x = np.column_stack(
                [w[rows].reshape(per_actor, -1) for w in (o, u, y)] + [np.full(per_actor, TARGET)]
            ).astype(np.float32)
            requests.append(0.5 * (actor(torch.from_numpy(x)).numpy()[:, :2] + 1))
        prior = u[:, -1, :2]
        desired = np.vstack(requests).astype(command_dtype)
        command = np.clip(prior + np.clip(desired - prior, -RATE, RATE), 0, 1)
        change = np.abs(command - prior)
        if change.max() > RATE + 1e-6:
            raise ValueError(f"Move limit exceeded at step {step + 1}")
        travel.append(change.sum(axis=1))
        effective = command
        if PULSE.start <= step < PULSE.stop:
            effective = np.clip(trim + gains * (command - trim), 0, 1)
        external = record[idx + step, 2:4]
        # The policy sees commands. The plant receives the gain-scaled inputs.
        u = append(u, np.column_stack([command, external]).astype(np.float32))
        v = append(v, np.column_stack([effective, external]).astype(np.float32))
        obs, level = np.empty_like(o[:, -1]), np.empty_like(y[:, -1])
        for fit, model in predictors.items():
            rows = trials.fit.values == fit
            obs[rows], level[rows] = model.advance(v[rows], o[rows], y[rows])
        o, y = append(o, obs), append(y, level)
        outside.append(np.maximum(0, np.maximum(-obs, obs - 1)).sum(axis=1))
        output.append(level[:, 0])
    traces = np.array(output).T
    if not np.isfinite(traces).all():
        raise FloatingPointError("Nonfinite drum level")
    grouped = traces.reshape(-1, len(INPUT_GAINS), len(starts), STEPS)
    unit = INPUT_GAINS.index(1.0)
    nominal = np.broadcast_to(grouped[:, unit : unit + 1], grouped.shape).reshape(traces.shape)
    np.testing.assert_allclose(traces[:, : PULSE.start], nominal[:, : PULSE.start], atol=1e-5)
    deviation = traces[:, PULSE] - nominal[:, PULSE]
    error = traces[:, PULSE] - TARGET
    trials["mae"] = np.abs(error).mean(axis=1)
    trials["deviation"] = np.abs(deviation).mean(axis=1)
    trials["rmse"] = np.sqrt((error**2).mean(axis=1))
    trials["travel"] = np.array(travel)[PULSE].sum(axis=0)
    penalties = 50 * np.array(outside)[PULSE].sum(axis=0)
    trials["return"] = -2000 * trials.rmse**2 - 2 * trials.travel - penalties
    reconstructed = -20 * (error**2).sum(axis=1) - 2 * trials.travel - penalties
    np.testing.assert_allclose(trials["return"], reconstructed, rtol=2e-6, atol=2e-5)
    trials["recovery"] = np.abs(traces[:, PULSE.stop :] - TARGET).mean(axis=1)
    return trials, traces


def contrast(diff):
    margin = t.ppf(0.975, len(diff) - 1) * diff.sem()
    return diff.mean(), diff.mean() - margin, diff.mean() + margin


def summarize(trials, out):
    keys = ["wc", "model", "gain"]
    cells = trials.groupby(keys + ["method", "seed"])[METRICS].mean()
    cells.groupby(keys + ["method"]).mean().to_csv(out / "summary.csv")
    effects = []
    for key, group in cells.reset_index().groupby(keys):
        sample = group.pivot(index="seed", columns="method", values="mae")
        for baseline in sample.columns.drop("GIRAC"):
            effects.append((*key, baseline, *contrast(sample.GIRAC - sample[baseline])))
    fields = keys + ["baseline", "difference", "lower", "upper"]
    pd.DataFrame(effects, columns=fields).to_csv(out / "contrasts.csv", index=False)
    shifted = trials.query("gain != 1")
    per_seed = cells.reset_index().query("gain != 1").groupby(["method", "seed"])[METRICS].mean()
    pooled = per_seed.groupby("method").mean()
    pooled["sd"] = per_seed.mae.groupby("method").std()
    paired = per_seed.mae.unstack(0)
    for method in paired.columns.drop("GIRAC"):
        pooled.loc[method, ["delta", "low", "high"]] = contrast(paired.GIRAC - paired[method])
    pooled.to_csv(out / "pooled.csv")

    excluded = {}
    for wc in (1, 2):
        for fit in MODEL_SEEDS:
            rem = shifted.query("wc != @wc or fit != @fit")
            by_cell = rem.groupby(keys + ["method", "seed"]).mae.mean()
            score = by_cell.groupby(["method", "gain"]).mean().unstack()
            if wc == 1 and fit == MODEL_SEEDS[0]:
                score.to_csv(out / "independent_fits.csv")
            excluded[f"drop_wc{wc}_{fit}"] = score.mean(axis=1)
    pd.DataFrame(excluded).to_csv(out / "remove_one_gru.csv")
    print(pooled[["mae", "rmse", "recovery", "deviation"]].sort_values("mae").round(5))


def evaluate(policies, models, out, check, extended):
    methods = (*METHODS, *NEW)
    if extended:
        methods += EXTENDED
    actors = {
        (mode.removesuffix("-encoder"), seed): load_actor(2, mode, seed, policies)
        for mode in methods
        for seed in SEEDS
    }
    groups = ("", *EXTENDED) if extended else ("",)
    records = {name: [] for name in groups}
    for wc in (1, 2):
        trials, levels = run(wc, actors, models)
        for name in groups:
            (out / name).mkdir(parents=True, exist_ok=True)
            keep = trials.method.eq(name) if name else ~trials.method.isin(EXTENDED)
            records[name].append(trials[keep])
            path = f"wc{wc}_outputs.npz"
            if check:
                with np.load(DATA / "results" / name / path) as saved:
                    np.testing.assert_allclose(levels[keep], saved["level"], atol=1e-6)
            np.savez_compressed(out / name / path, level=levels[keep])
        print(f"WC{wc}: {len(trials)} trials", flush=True)
    for name, frames in records.items():
        rows = pd.concat(frames, ignore_index=True)
        if check:
            expected = pd.read_csv(DATA / "results" / name / "runs.csv")
            pd.testing.assert_frame_equal(
                rows, expected, check_dtype=False, check_exact=False, rtol=1e-6, atol=1e-6
            )
        rows.to_csv(out / name / "runs.csv", index=False)
    summarize(pd.read_csv(out / "runs.csv"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DATA / "models")
    parser.add_argument("--policies", type=Path, default=DATA / "policies")
    parser.add_argument("--out", type=Path, default=RUNS / "results")
    parser.add_argument("--extended", action="store_true", help="Also run CHAIN and AQ-TD3")
    parser.add_argument(
        "--check", action="store_true", help="Compare levels and scores to the archive"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(**vars(args))
