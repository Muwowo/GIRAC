"""Regenerate the three synthetic records used for simulator fitting and resets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from experiments import RUNS
from experiments.shared.common import raw_frame
from experiments.shared.environments import NNS_GAINS


def inputs(seed, n):
    rng = np.random.RandomState(seed)
    signals = []
    for ar, ma in [([1, -0.8], [1, -0.3]), ([1, -0.6, -0.15], [1, -0.5])]:
        x = lfilter(ma, ar, rng.standard_normal(n))
        signals.append((x - x.min()) / (np.ptp(x) + 1e-10))
    return np.column_stack(signals)


def generate(condition, n=5000):
    seed = 41 + condition
    u = inputs(seed, n)
    ro, ry, ru, c = NNS_GAINS[condition - 1]
    x = np.zeros((n + 3, 4))
    x[3] = np.random.RandomState(seed).randn(4) * 0.2
    v = np.vstack((np.zeros(2), ru * u))
    for t in range(3, n + 2):
        a, b, d, _ = x[t]
        # Observations use the preceding input. The output uses the current input.
        (p, q), (i, j), (k, h) = v[t - 3 : t]
        forecast = (
            np.array([0.40, 0.38, 0.36, 0.38]) * x[t]
            + 0.12 * x[t - 1]
            + 0.08 * x[t - 2]
            + 0.05 * x[t - 3]
        )
        forecast[0] = forecast[0] + 0.15 * np.tanh(i) + 0.08 * np.tanh(p) + 0.10 * c * b
        forecast[1] = (
            forecast[1] + 0.12 * c * np.tanh(a * i) + 0.10 * np.tanh(j) + 0.06 * np.tanh(q)
        )
        forecast[2] = (
            forecast[2]
            + 0.10 * c * np.tanh(a * b)
            + 0.08 * np.tanh(i + j)
            + 0.06 * c * a * np.tanh(j)
        )
        A, B, D = np.clip(ro * forecast[:3], -0.95, 0.95)
        y = (
            forecast[3]
            + 0.10 * A
            + 0.06 * a
            + 0.08 * B
            + 0.05 * b
            + 0.06 * D
            + 0.04 * d
            + 0.05 * np.tanh(k)
            + 0.04 * np.tanh(h)
        )
        x[t + 1] = A, B, D, np.clip(ry * y, -2.5, 2.5)
    return pd.DataFrame(
        np.column_stack((u, x[3:])),
        columns=["u1", "u2", "o1", "o2", "o3", "y1"],
        index=pd.RangeIndex(1, n + 1, name="time"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "nns/records")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for condition in (1, 2, 3):
        frame = generate(condition)
        np.testing.assert_allclose(frame, raw_frame(1, condition), atol=1e-12, rtol=0)
        path = args.out / f"case1_wc_{condition}.csv"
        frame.to_csv(path)
        print(path)


if __name__ == "__main__":
    main()
