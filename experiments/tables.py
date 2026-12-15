"""Rebuild the paper tables from policy scores and process records."""

import pandas as pd
from scipy.stats import t

from experiments import DATA, NNS, STEAM, RUNS
from experiments.sintering.ranges import ranges

ORDER = ["DDPG", "TD3", "SWTD3", "VI-TD3", "PPO", "A2C", "GRAM", "QARL", "GIRAC"]


def controller_scores(scores, group):
    rows = scores[scores.score_group == group]
    nns = group == "Table_1"
    fields = ["deviation", "mae"] if nns else ["mae", "rmse", "peak_abs_error", "recovery_mae"]
    runs = rows.groupby(["method", "run"])
    if not runs.size().eq(4).all() or not runs.gain.nunique().eq(4).all():
        raise ValueError(f"{group}: expected four gain tests per policy")
    pooled = runs[fields].mean().groupby(level=0).mean()
    if nns:
        pooled["worst_mae"] = runs.mae.max().groupby(level=0).mean()
    by_gain = rows.groupby(["method", "gain"])[fields[0]].mean().unstack()
    by_gain.columns = [f"{fields[0]}_{gain:.2f}" for gain in by_gain]
    return by_gain.join(pooled).loc[[name for name in ORDER if name in pooled.index]]


def forecasts():
    short = pd.read_csv(STEAM / "surrogate_accuracy.csv")
    long = pd.read_csv(STEAM / "surrogate_long_rollouts.csv")
    trials = pd.concat(
        [
            short.query("cohort == 'all-one-step'"),
            short.query("cohort == 'common-25-step' and horizon == 25"),
            long.query("horizon == 200"),
        ]
    )
    models = ["GRU ensemble", "Damped linear", "Persistence"]
    level = trials[trials.channel == "output"]
    result = (
        level.pivot(index="model", columns=["wc", "horizon"], values="rmse")
        .loc[models]
        .sort_index(axis=1)
    )
    result.columns = [f"WC{wc}_{h}step" for wc, h in result.columns]
    return result


def paired_radius():
    metrics = ["mae", "deviation", "travel"]
    nns = pd.read_csv(NNS / "ablation.csv")
    steam = pd.read_csv(STEAM / "paired_training" / "seeds.csv").replace({"Full": "GIRAC"})
    rows = []
    for case, trials in (("NNS", nns), ("Steam", steam)):
        pairs = trials.groupby(["method", "seed"])[metrics].mean()
        full, zero = pairs.loc["GIRAC"], pairs.loc["Zero"]
        if not full.index.equals(zero.index):
            raise ValueError(f"{case}: unmatched policy seeds")
        for metric, delta in (full - zero).items():
            mean = delta.mean()
            margin = delta.sem() * t.ppf(0.975, len(delta) - 1)
            rows.append(
                (
                    case,
                    metric,
                    full[metric].mean(),
                    zero[metric].mean(),
                    mean,
                    mean - margin,
                    mean + margin,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "case",
            "metric",
            "GIRAC",
            "zero",
            "difference",
            "low",
            "high",
        ],
    ).set_index(["case", "metric"])


def build():
    scores = pd.read_csv(DATA / "scores.csv", dtype={"run": str})
    limits = ranges()
    limits["direction"] = "Both"
    limits.loc[limits.maximum < 0, "direction"] = "Increase"
    limits.loc[limits.minimum > 1, "direction"] = "Decrease"
    return {
        "table_1": controller_scores(scores, "Table_1"),
        "table_2": forecasts(),
        "table_3a": controller_scores(scores, "Table_3A"),
        "table_3b": controller_scores(scores, "Table_3B"),
        "table_4": limits,
        "table_b1": paired_radius(),
    }


if __name__ == "__main__":
    directory = RUNS / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in build().items():
        table.to_csv(directory / f"{name}.csv")
        print(f"\n{name}\n{table.round(4).to_string()}")
