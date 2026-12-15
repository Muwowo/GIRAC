"""GRU cascade and damped linear predictor for the steam generator."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.shared.common import data, dimensions, parts, split_bounds
from experiments.shared.policies import MODEL_SEEDS
from girac.surrogate import Surrogate, fit_surrogate

from . import RUNS

WINDOW = 4
RETENTION = (0.0, 0.5, 0.8, 0.95, 0.99)


@dataclass(frozen=True)
class FitConfig:
    surrogate_seed: int
    surrogate_epochs: int = 150
    protocol: str = "heldout"
    dimensions: tuple = dimensions(2)
    window: int = WINDOW


class Cascade:
    def __init__(self, path):
        self.model = Surrogate.create(dimensions(2))
        self.model.load_weights(torch.load(path, weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def advance(self, u, o, y):
        inputs = (torch.as_tensor(a, dtype=torch.float32) for a in (u, o, y))
        obs, level = self.model.predict(*inputs)
        return obs.numpy(), level.numpy()


def design(*arrays):
    n = len(arrays[0])
    return np.column_stack((np.ones(n), *(a.reshape(n, -1) for a in arrays)))


def regress(x, target):
    penalty = np.eye(x.shape[1]) * 1e-3
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x / len(x) + penalty, x.T @ target / len(x))


@dataclass
class DampedLinear:
    obs_retention: float
    output_retention: float
    obs_weights: np.ndarray
    output_weights: np.ndarray

    def advance(self, u, o, y):
        obs = self.obs_retention * o[:, -1] + design(u) @ self.obs_weights
        updated = append(o, obs)
        level = self.output_retention * y[:, -1] + design(u, updated) @ self.output_weights
        return obs, level

    @classmethod
    def load(cls, path):
        with np.load(path) as payload:
            return cls(
                float(payload["obs_retention"]),
                float(payload["output_retention"]),
                payload["obs_weights"],
                payload["output_weights"],
            )


def load_models(wc, folder):
    models = {
        seed: Cascade(folder / f"surrogate_case2_wc{wc}_seed{seed}.pt") for seed in MODEL_SEEDS
    }
    models[-1] = DampedLinear.load(folder / f"damped_linear_case2_wc{wc}.npz")
    return models


def append(window, value):
    return np.concatenate((window[:, 1:], value[:, None]), axis=1)


def origins(start, end, horizon):
    if horizon == 1:
        return np.arange(start + WINDOW, end)
    return np.linspace(start + WINDOW, end - horizon, 20, dtype=int)


def history(series, starts):
    return series[starts[:, None] + np.arange(-WINDOW, 0)]


def forecast(model, values, starts, horizon):
    u, o, y = parts(values, 2)
    obs, level = history(o, starts), history(y, starts)
    predictions = []
    for step in range(horizon):
        next_obs, next_level = model.advance(history(u, starts + step + 1), obs, level)
        predictions.append(np.column_stack((next_obs, next_level)))
        obs, level = append(obs, next_obs), append(level, next_level)
    return np.stack(predictions, axis=1)


def truth(values, starts, horizon):
    return values[starts[:, None] + np.arange(horizon), 4:]


def fit_linear(values, train_end, val_end):
    u, o, y = parts(values, 2)
    idx = np.arange(WINDOW, train_end)
    inputs = history(u, idx + 1)
    features_o = design(inputs)
    features_y = design(inputs, history(o, idx + 1))
    starts = origins(train_end, val_end, 25)
    reference = truth(values, starts, 25)
    best = None
    scores = []
    for a, b in product(RETENTION, repeat=2):
        model = DampedLinear(
            a,
            b,
            regress(features_o, o[idx] - a * o[idx - 1]),
            regress(features_y, y[idx] - b * y[idx - 1]),
        )
        err = forecast(model, values, starts, 25) - reference
        score = np.mean(err[..., :-1] ** 2) + np.mean(err[..., -1] ** 2)
        scores.append(dict(obs_retention=a, output_retention=b, score=score))
        if best is None or score < best[0]:
            best = score, model
    return best[1], scores


def fit(folder):
    folder.mkdir(parents=True, exist_ok=True)
    gru, linear = [], []
    for wc in (1, 2):
        values = data(2, wc)
        _, train_end, val_end, _ = split_bounds(len(values))
        model, scores = fit_linear(values, train_end, val_end)
        np.savez(folder / f"damped_linear_case2_wc{wc}.npz", **vars(model))
        linear.extend(dict(wc=wc, **row) for row in scores)
        for seed in MODEL_SEEDS:
            model, trace = fit_surrogate(
                FitConfig(seed), values[:train_end], values[train_end:val_end]
            )
            torch.save(model.weights(), folder / f"surrogate_case2_wc{wc}_seed{seed}.pt")
            best = float("inf")
            for row in trace:
                if row["validation_mse_sum"] < best - 1e-8:
                    best = row["validation_mse_sum"]
                    epoch = row["epoch"]
            print(
                f"WC{wc}, GRU {seed}: selected epoch {epoch}, validation loss {best:.6g}",
                flush=True,
            )
            for row in trace:
                gru.append(
                    (
                        wc,
                        seed,
                        row["epoch"],
                        row["train_mse_sum"],
                        row["validation_mse_sum"],
                        row["epoch"] == epoch,
                    )
                )
    pd.DataFrame(linear).to_csv(folder / "linear_fit.csv", index=False)
    fields = ["wc", "seed", "epoch", "train_loss", "validation_loss", "selected"]
    pd.DataFrame(gru, columns=fields).to_csv(folder / "gru_fit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "models")
    torch.set_num_threads(1)
    fit(parser.parse_args().out)
