"""Recenter each channel at its pre-test median without changing the source span."""

import numpy as np
import pandas as pd

from experiments import DATA, RUNS

CHANNELS = [
    "Trolley speed",
    "Ignition flue flow",
    *(f"Windbox {n} pressure" for n in range(20, 24)),
]


def coordinates():
    records = pd.read_csv(DATA / "sintering" / "records.csv")
    records.columns = CHANNELS
    source = records.iloc[:799]
    center = records.iloc[-267:-167].median()
    span = source.max() - source.min()
    test = records.tail(167)
    original = (test - source.min()) / span
    recentered = 0.5 + (test - center) / span
    return original, recentered, center, span


def ranges():
    original, recentered, center, span = coordinates()
    inside = recentered.ge(0) & recentered.le(1)
    delta = recentered.diff().abs()
    moves = delta > 1e-8
    feasible = moves & (delta <= 0.17 + 1e-8) & inside & inside.shift(fill_value=False)
    frame = pd.DataFrame(
        {
            "minimum": original.min(),
            "maximum": original.max(),
            "center": center,
            "span": span,
            "inside": inside.sum(),
            "moves": moves.sum(),
            "feasible": feasible.sum(),
        }
    ).rename_axis("channel")
    return frame


if __name__ == "__main__":
    table = ranges()
    expected = pd.read_csv(DATA / "sintering" / "operating_ranges.csv", index_col=0)
    np.testing.assert_allclose(table, expected)
    RUNS.mkdir(exist_ok=True)
    table.to_csv(RUNS / "operating_ranges.csv")
    print(table.round(4).to_string())
