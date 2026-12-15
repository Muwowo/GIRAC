"""One-step and recursive forecasts under recorded steam generator inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.shared.common import data, split_bounds
from experiments.shared.policies import MODEL_SEEDS

from . import DATA, RUNS
from .models import forecast, load_models, origins, truth


class Persistence:
    def advance(self, u, o, y):
        return o[:, -1], y[:, -1]


def predictions(models, record, starts, horizon):
    output = {name: forecast(model, record, starts, horizon) for name, model in models.items()}
    output["GRU ensemble"] = np.mean([output[f"GRU-{s}"] for s in MODEL_SEEDS], axis=0)
    return output


def evaluate(wc, folder):
    values = data(2, wc)
    _, train, val, end = split_bounds(len(values))
    models = {
        f"GRU-{seed}" if seed > 0 else "Damped linear": model
        for seed, model in load_models(wc, folder).items()
    }
    models["Persistence"] = Persistence()
    short, long = [], []
    for span in (1, 25, 200):
        starts = origins(val, end, span)
        actual = truth(values, starts, span)
        estimates = predictions(models, values, starts, span)
        if span != 200:
            validation = origins(train, val, span)
            reference = truth(values, validation, span)
            fitted = predictions(models, values, validation, span)
        for name, prediction in estimates.items():
            error = prediction - actual
            if span != 200:
                width = np.quantile(abs(fitted[name] - reference), 0.90, axis=0, method="higher")
            for h in range(span):
                for label, channels in (
                    ("observation", slice(None, -1)),
                    ("output", slice(-1, None)),
                ):
                    e = error[:, h, channels]
                    row = dict(
                        case=2,
                        wc=wc,
                        model=name,
                        horizon=h + 1,
                        channel=label,
                        n_test=len(starts),
                        rmse=np.sqrt(np.mean(e**2)),
                        mae=np.mean(abs(e)),
                        bias=np.mean(e),
                    )
                    if span == 200:
                        long.append(dict(**row, max_horizon=span))
                    else:
                        limit = width[h, channels]
                        short.append(
                            dict(
                                **row,
                                n_val=len(validation),
                                cohort="all-one-step" if span == 1 else "common-25-step",
                                empirical_coverage=np.mean(abs(e) <= limit),
                                mean_interval_width=2 * limit.mean(),
                            )
                        )
    return pd.DataFrame(short), pd.DataFrame(long)


def report(models, out, check):
    out.mkdir(parents=True, exist_ok=True)
    frames = [evaluate(wc, models) for wc in (1, 2)]
    short, long = (pd.concat(group, ignore_index=True) for group in zip(*frames))
    for scores, name in ((short, "surrogate_accuracy"), (long, "surrogate_long_rollouts")):
        path = f"{name}.csv"
        if check:
            expected = pd.read_csv(DATA / "results" / path)
            pd.testing.assert_frame_equal(
                scores[expected.columns],
                expected,
                check_dtype=False,
                check_exact=False,
                rtol=1e-5,
                atol=1e-6,
            )
        scores.to_csv(out / path, index=False)
    endpoints = pd.concat(
        [short.query("cohort == 'all-one-step' or horizon == 25"), long.query("horizon == 200")]
    )
    rows = endpoints.query(
        "channel == 'output' and model in ['GRU ensemble', 'Damped linear', 'Persistence']"
    )
    table = rows.pivot(index="model", columns=["wc", "horizon"], values="rmse")
    print(table.sort_index(axis=1).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DATA / "models")
    parser.add_argument("--out", type=Path, default=RUNS / "results")
    parser.add_argument("--check", action="store_true", help="Compare with the reference forecasts")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.models, args.out, args.check)
