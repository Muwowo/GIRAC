"""Check archived trajectories by direct propagation of the plant equations."""

import numpy as np
import pandas as pd

from .policies import DATA

RESULTS = DATA / "scores"
BASE = {"A2C", "DDPG", "GIRAC", "PPO", "TD3"}
RECENT = {"SWTD3", "VI-TD3"}
PAIRED_SEEDS = {str(s) for s in range(17, 718, 100)}
TRANSFER_SEEDS = {str(s) for s in range(17, 418, 100)}


def check_coverage(keys):
    runs = keys.groupby(["cohort", "method"]).run.agg(set)
    assert set(keys.cohort) == {"matched", "archive"}
    assert set(runs.loc["matched"].index) == BASE | RECENT
    assert set(runs.loc["archive"].index) == BASE | RECENT | {"GRAM", "QARL"}
    for (cohort, method), ids in runs.items():
        if cohort == "matched":
            assert ids == PAIRED_SEEDS
        elif method in RECENT:
            assert ids == TRANSFER_SEEDS
        else:
            assert len(ids) == 5 and all(run.startswith("run_") for run in ids)


def wc1_step(obs, level, current, previous):
    u, v = current.T
    a, b, _ = obs[:, -1].T
    delayed = np.tanh(previous)
    delta = np.column_stack(
        [
            0.15 * np.tanh(u) + 0.08 * delayed[:, 0] + 0.10 * b,
            0.12 * np.tanh(a * u) + 0.10 * np.tanh(v) + 0.06 * delayed[:, 1],
            0.10 * np.tanh(a * b) + 0.08 * np.tanh(u + v) + 0.06 * a * np.tanh(v),
        ]
    )
    nxt = np.clip(
        0.05 * obs[:, 0]
        + 0.08 * obs[:, 1]
        + 0.12 * obs[:, 2]
        + [0.40, 0.38, 0.36] * obs[:, 3]
        + delta,
        -0.95,
        0.95,
    )
    y = np.clip(
        level @ [0.05, 0.08, 0.12, 0.38]
        + nxt @ [0.10, 0.08, 0.06]
        + obs[:, -1] @ [0.06, 0.05, 0.04]
        + 0.05 * np.tanh(u)
        + 0.04 * np.tanh(v),
        -2.5,
        2.5,
    )
    return nxt, y


def replay_commands():
    """Propagate every command through Appendix A independently of the simulator."""
    order = ["cohort", "method", "run", "start", "gain"]
    frame = pd.read_csv(RESULTS / "traces.csv.gz", dtype={"run": str}).sort_values(order + ["step"])
    starts = np.array([3754, 4065, 4376, 4687, 4999])
    gains = np.array([0.70, 0.85, 1.00, 1.15, 1.30])
    keys = frame[order].drop_duplicates()
    check_coverage(keys)
    assert not frame.duplicated(order + ["step"]).any()
    counts = keys.groupby(order[:3]).size()
    assert counts.eq(len(starts) * len(gains)).all()
    np.testing.assert_array_equal(keys.start, np.tile(starts.repeat(len(gains)), len(counts)))
    np.testing.assert_array_equal(keys.gain, np.tile(gains, len(counts) * len(starts)))
    np.testing.assert_array_equal(frame.step, np.tile(np.arange(1, 201), len(keys)))

    data = pd.read_csv(DATA / "case1_wc_1.csv", index_col=0).to_numpy(np.float32)
    history = data[keys.start.to_numpy()[:, None] + np.arange(-4, 0)].astype(float)
    obs, level = history[:, :, 2:5], history[:, :, 5]
    previous = np.clip(history[:, -1, :2], -1, 1)
    commands = frame[["u1", "u2"]].to_numpy().reshape(-1, 200, 2)
    changes = np.diff(commands, axis=1, prepend=previous[:, None])
    assert np.max(abs(changes)) <= 0.100001 and np.max(abs(commands)) <= 1.000001
    np.testing.assert_allclose(abs(changes).sum(axis=2).ravel(), frame.movement, atol=1e-7)
    np.testing.assert_allclose(frame.error, frame.output - 0.40, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        frame.reward, -20 * frame.error**2 - 2 * frame.movement, atol=1e-12, rtol=0
    )

    # Scale at issue time, so that sample 151 retains the gain of its delayed tap.
    effective = commands.copy()
    effective[:, 50:150] *= keys.gain.to_numpy()[:, None, None]
    outputs = np.empty((len(keys), 200))
    scaled = np.empty((len(keys), 100))
    transfer = (keys.cohort.eq("archive") & keys.gain.ne(1)).to_numpy()
    for i in range(200):
        nxt, y = wc1_step(obs, level, effective[:, i], previous)
        if 50 <= i <= 150:
            z, y0 = wc1_step(obs, level, commands[:, i], commands[:, i - 1])
            if i < 150:
                shift = np.column_stack((nxt - z, y - y0))
                scale = np.abs(np.column_stack((z, y0))) + 0.1
                scaled[:, i - 50] = (np.abs(shift) / scale).max(axis=1)
            else:
                bound = abs(keys.gain.to_numpy() - 1) * (abs(commands[:, i - 1]) @ [0.008, 0.0048])
                assert (abs(y - y0) <= bound + 1e-12).all()
                assert bound.max() <= 0.00384 + 1e-12
                print(
                    "Transfer sample 151, max change and bound",
                    abs(y - y0)[transfer].max(),
                    bound[transfer].max(),
                )
        outputs[:, i] = y
        obs[:, :-1], obs[:, -1] = obs[:, 1:].copy(), nxt
        level[:, :-1], level[:, -1] = level[:, 1:].copy(), y
        previous = effective[:, i]
    np.testing.assert_allclose(outputs.ravel(), frame.output, atol=1e-6, rtol=0)
    nominal = outputs.reshape(-1, 5, 200)[:, 2:3]
    deviations = abs(outputs.reshape(-1, 5, 200) - nominal)
    np.testing.assert_allclose(deviations.ravel(), frame.deviation, atol=1e-6, rtol=0)
    pulse = frame.query("cohort == 'archive' and gain != 1 and 51 <= step <= 150")
    assert len(pulse) == 90000 and (pulse.residual <= pulse.bound + 1e-6).all()
    np.testing.assert_allclose(scaled[transfer].ravel(), pulse.residual, atol=2e-6, rtol=0)
    print("Transfer test, max scaled displacement", pulse.residual.max())
    print("Independent plant replay, max output error", abs(outputs.ravel() - frame.output).max())


def main():
    replay_commands()
    trials = pd.read_csv(RESULTS / "trials.csv")
    index = ["window", "cohort", "method", "gain", "run", "start"]
    assert not trials.duplicated(index).any()
    assert len(trials) == 3 * (7 * 8 + 9 * 5) * 5 * 5
    assert set(trials.window) == {"pulse", "full", "recovery"}
    assert np.isfinite(trials[["mae", "rmse", "total_return", "deviation"]]).all().all()
    assert trials.query("gain == 1").deviation.eq(0).all()
    assert (
        trials.query("window == 'pulse' and gain != 1").max_residual
        <= trials.query("window == 'pulse' and gain != 1").max_bound + 1e-6
    ).all()

    prior = pd.read_csv(RESULTS / "replay.csv").set_index("gain")
    girac = trials.query(
        "window == 'pulse' and gain != 1 and cohort == 'archive' and method == 'GIRAC'"
    )
    by_gain = girac.groupby("gain")
    for metric, expected in [("mae", "feedback_mae"), ("deviation", "feedback_nominal_deviation")]:
        np.testing.assert_allclose(by_gain[metric].mean(), prior[expected], rtol=0, atol=1e-8)

    # Check the matched policies against their original 200-step unit-gain runs.
    reference = pd.read_csv(RESULTS / "unit_gain.csv")
    reference = reference.query("wc == 1 and shift == 'none' and seed >= 0").copy()
    reference["method"] = reference.method.str.removesuffix("-encoder")
    reference["run"] = reference.seed.astype(str)
    observed = trials.query(
        "window == 'full' and gain == 1 and cohort == 'matched' and method in @BASE"
    )
    labels = ["method", "run", "start"]
    paired = observed.merge(reference, on=labels, validate="one_to_one", suffixes=("", "_old"))
    assert len(paired) == len(observed) == 200
    np.testing.assert_allclose(paired.mae, paired.mae_old, rtol=0, atol=1e-6)
    np.testing.assert_allclose(paired.total_return, paired.return_sum, rtol=1e-5, atol=1e-4)
    print("Matched unit-gain trajectories and archived GIRAC pulse summaries agree.")


if __name__ == "__main__":
    main()
