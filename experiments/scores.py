"""Export all controller runs, keeping transfer and direct training separate."""

import argparse

from experiments import NNS, STEAM, DATA, RUNS
import pandas as pd
import numpy as np


def nonlinear(path):
    df = pd.read_csv(path / "run_means.csv", dtype={"run": str})
    df = df.query("window == 'pulse' and gain != 1").copy()
    df["experiment"] = df.cohort.map({"archive": "NNS_transfer", "matched": "NNS_direct"})
    df["selection"] = np.where(df.run.str.startswith("run_"), "training_return", "last_episode")
    df["score_group"] = np.where(
        (df.method.isin(["CHAIN", "AQ-TD3"])) | (df.cohort == "matched"), "extended", "Table_1"
    )
    df = df.rename(columns={"total_movement": "travel", "total_return": "return"})
    keys = ["cohort", "method", "run", "gain"]
    trace = pd.read_csv(
        path / "traces.csv.gz",
        dtype={"run": str},
        usecols=keys + ["start", "step", "output"],
    )
    trace = trace.query("gain != 1 and step > 50").copy()
    trace["abs_error"] = (trace.output - 0.4).abs()
    by_start = trace.groupby(keys + ["start"])
    assert by_start.step.nunique().eq(150).all() and by_start.size().eq(150).all()
    pulse = trace[trace.step <= 150].groupby(keys + ["start"]).abs_error
    stats = pulse.agg(peak_abs_error="max", pulse_mae="mean")
    stats["recovery_mae"] = trace[trace.step > 150].groupby(keys + ["start"]).abs_error.mean()
    assert stats.groupby(keys).size().eq(5).all()
    df = df.join(stats.groupby(keys).mean(), on=keys, validate="1:1")
    np.testing.assert_allclose(df.pulse_mae, df.mae, rtol=0, atol=1e-6)
    return df


def steam(path):
    frames = []
    x = pd.read_csv(path / "runs.csv", dtype={"seed": str})
    for wc, g in x.groupby("wc"):
        y = np.load(path / f"wc{wc}_outputs.npz")["level"]
        err = abs(y[:, 50:150] - 0.5)
        np.testing.assert_allclose(err.mean(axis=1), g.mae, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            abs(y[:, 150:] - 0.5).mean(axis=1), g.recovery, rtol=0, atol=1e-6
        )
        x.loc[g.index, "peak_abs_error"] = err.max(axis=1)
    x = x.rename(columns={"recovery": "recovery_mae"})
    x = x.query("gain != 1")
    for name, rows in [("A", x), ("B", x.query("wc != 1 or fit != 17"))]:
        fields = [
            "mae",
            "rmse",
            "peak_abs_error",
            "recovery_mae",
            "deviation",
            "travel",
            "return",
        ]
        cells = rows.groupby(["method", "seed", "gain", "wc", "model"])[fields].mean()
        assert cells.groupby(["method", "seed", "gain"]).size().eq(4).all()
        df = (
            cells.groupby(["method", "seed", "gain"])
            .mean()
            .reset_index()
            .rename(columns={"seed": "run"})
        )
        df["experiment"] = "steam_all" if name == "A" else "steam_excluding_training_fit"
        df["selection"] = "last_episode"
        df["score_group"] = np.where(
            df.method.isin(["CHAIN", "AQ-TD3"]), "extended", "Table_3" + name
        )
        frames.append(df)
    return pd.concat(frames)


def compute(nonlinear_dir=NNS, steam_dir=STEAM):
    cols = [
        "experiment",
        "method",
        "run",
        "selection",
        "gain",
        "score_group",
        "mae",
        "rmse",
        "peak_abs_error",
        "recovery_mae",
        "deviation",
        "travel",
        "return",
    ]
    scores = pd.concat(
        [
            fn(path / sub)[cols]
            for fn, path in [(nonlinear, nonlinear_dir), (steam, steam_dir)]
            for sub in (".", "CHAIN", "AQ-TD3")
        ]
    )
    assert not scores.duplicated(cols[:3] + ["gain"]).any() and scores.notna().all().all()
    assert scores.groupby("experiment").size().to_dict() == {
        "NNS_transfer": 220,
        "NNS_direct": 288,
        "steam_all": 180,
        "steam_excluding_training_fit": 180,
    }
    assert scores.groupby(cols[:3]).gain.nunique().eq(4).all()
    scores["method_source"] = scores.method.map(
        {
            "CHAIN": "Tang and Berseth (NeurIPS 2024), TD3 with policy churn regularization, doi:10.52202/079017-0490",
            "AQ-TD3": "Omura et al. (ICML 2025), annealed expectile",
            "SWTD3": "Saglam et al. (Neural Processing Letters 2024), Algorithm 1, doi:10.1007/s11063-024-11461-y",
            "VI-TD3": "Oren et al. (NeurIPS 2025), fixed expectile",
        }
    ).fillna("See manuscript")
    order = [
        "DDPG",
        "TD3",
        "SWTD3",
        "VI-TD3",
        "PPO",
        "A2C",
        "GRAM",
        "QARL",
        "GIRAC",
        "CHAIN",
        "AQ-TD3",
    ]
    assert set(scores.method) == set(order)
    scores["method"] = pd.Categorical(scores.method, categories=order, ordered=True)
    scores = scores.sort_values(["experiment", "method", "run", "gain"])
    return scores.reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-runs", action="store_true", help="Use freshly replayed NNS and steam trials"
    )
    args = parser.parse_args()
    if args.from_runs:
        scores = compute(RUNS / "nns/scores", RUNS / "steam/results")
    else:
        scores = compute()
    expected = pd.read_csv(DATA / "scores.csv", dtype={"run": str})
    pd.testing.assert_frame_equal(
        scores.astype({"method": str}),
        expected,
        check_dtype=False,
        check_categorical=False,
        atol=1e-8,
        rtol=1e-10,
    )
    RUNS.mkdir(exist_ok=True)
    scores.to_csv(RUNS / "scores.csv", index=False)
    print(f"Verified {len(scores)} policy and gain combinations.")
