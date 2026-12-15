"""Verify all NNS feedback trajectories, clip rules and command sensitivity."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import pulses as experiment
from .policies import DATA

TRIALS = ["cohort", "method", "run", "gain"]


def check_commands(frame, out):
    ids = TRIALS + ["start"]
    data = frame.sort_values(ids + ["step"]).copy()
    cases = data.groupby(ids)
    change = cases[["u1", "u2"]].diff()
    assert data[["u1", "u2"]].abs().to_numpy().max() <= 1 + 1e-6
    assert change.abs().max().max() <= 0.10 + 1e-6
    used = data.step > 1
    np.testing.assert_allclose(
        change[used].abs().sum(axis=1), data.loc[used, "movement"], atol=1e-7
    )
    data["du2"] = change.u2
    prev = data.groupby(ids).du2.shift()
    data["reverse"] = (data.du2 * prev < 0) & (data.du2.abs() > 1e-5) & (prev.abs() > 1e-5)
    data["at_limit"] = data.du2.abs() >= 0.1 - 1e-6
    data["distance2"] = data.du2.abs()
    pulse = data.query("cohort == 'archive' and 51<=step<=150")
    rows = []
    for (method, gain), f in pulse.groupby(["method", "gain"]):
        rows.append(
            [
                method,
                gain,
                f.movement.mean(),
                f.distance2.mean(),
                f.at_limit.mean(),
                f.loc[f.step > 51, "reverse"].mean(),
            ]
        )
    by_gain = pd.DataFrame(
        rows, columns=["method", "gain", "move", "move2", "limited", "reversals"]
    )
    by_gain.to_csv(out / "input_activity.csv", index=False)
    print(by_gain.query("method=='GIRAC'").to_string(index=False))
    g = by_gain.query("method=='GIRAC' and gain!=1").mean(numeric_only=True)
    print("Travel share, rate and reversal fractions", g.move2 / g.move, g.limited, g.reversals)


def verify(out):
    data = pd.read_csv(DATA / "scores/traces.csv.gz", dtype={"run": str})
    check_commands(data, out)
    scores, history_test = [], []
    grouped = data.groupby(TRIALS, sort=False)
    cols = ["u1", "u2", "output", "error", "movement", "reward", "residual", "bound"]
    for cohort, method, run, actor in experiment.controllers():
        history = []
        if cohort == "archive" and method == "GIRAC":

            def remember(module, args, value):
                history.append((args[0].clone(), value.clone()))

            actor.actor.register_forward_hook(remember)
        for gain in experiment.INPUT_GAINS:
            history.clear()
            trial = experiment.rollout(actor, gain)
            original = grouped.get_group((cohort, method, run, gain))
            np.testing.assert_array_equal(trial[["start", "step"]], original[["start", "step"]])
            np.testing.assert_allclose(
                trial[cols], original[cols], rtol=0, atol=1e-7, equal_nan=True
            )
            delta = (
                pd.DataFrame(abs(trial[cols].to_numpy() - original[cols].to_numpy()))
                .max(axis=0)
                .to_numpy()
            )
            scores.append([cohort, method, run, gain, len(trial), *delta])
            if not history:
                continue
            # Counterfactual commands at fixed histories, with the original inference batch.
            states = torch.stack([h[0] for h in history])[50:150]
            requests = torch.stack([h[1] for h in history])[50:150]
            prior = states[:, :, 18:20]
            moves = (requests - prior).clamp(-0.1, 0.1)
            applied = (prior + moves).clamp(-1, 1)
            np.testing.assert_allclose(
                applied.numpy().reshape(-1, 2),
                trial.loc[trial.step.between(51, 150), ["u1", "u2"]],
                atol=1e-6,
            )
            edited = states.clone()
            edited[:, :, 12:18:2] = states[:, :, 18:19]
            changed = torch.stack([actor(state) for state in edited])
            err = (changed[:, :, 1] - requests[:, :, 1]).abs().mean().item()
            reverse = (
                (moves[:, :, 1] * (changed[:, :, 1] - prior[:, :, 1]) < 0).float().mean().item()
            )
            shift = (edited - states).abs().amax(dim=2).mean().item()
            history_test.append([run, gain, shift, err, reverse])
        print(cohort, method, run, len(scores), flush=True)
    test = pd.DataFrame(scores, columns=TRIALS + ["samples"] + cols)
    assert not test.duplicated(TRIALS).any()
    assert len(test) == grouped.ngroups
    assert test.samples.sum() == len(data) == (7 * 8 + 9 * 5) * 5 * 5 * 200
    test.to_csv(out / "replay_errors.csv", index=False)
    print("Maximum replay differences", test[cols].max().to_dict())
    h = pd.DataFrame(
        history_test,
        columns=["run", "gain", "history_shift", "command_shift", "opposite_direction"],
    )
    h.to_csv(out / "first_input_history.csv", index=False)
    print(h.groupby("gain").mean(numeric_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=experiment.RESULTS / "checks")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with torch.inference_mode():
        verify(args.out)
