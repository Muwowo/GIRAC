"""Measurement rescaling, input-gain counterfactuals and command replay."""

import argparse
import copy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

from experiments.shared.common import SPECS, data, encoder, parts, split_bounds
from experiments.shared.policies import INPUT_GAINS, STEPS
from girac.agent import GIRAC, Network, Training
from girac.networks import GIRACActor

from .plant import PLANT, PULSE_OFF, PULSE_ON, STARTS
from .policies import DATA
from .pulses import RESULTS

ARCHIVE = DATA / "transfer/GIRAC"
PGD_RADIUS = 0.25
GAINS = tuple(gain for gain in INPUT_GAINS if gain != 1.0)
UNITY = INPUT_GAINS.index(1.0)
TESTS = ("Observation scale", "Output gain, fixed target", "Output coordinate and target")


def scale_test(obs, inputs, outputs, target, gain, mode):
    if mode == "Observation scale":
        return obs * gain, inputs, outputs, target
    if mode == "Output coordinate and target":
        return obs, inputs, outputs * gain, target * gain
    return obs, inputs, outputs * gain, target


def features(obs, inputs, outputs, target):
    history = torch.cat((obs, inputs, outputs), dim=-1)
    normalized = (history - history.mean(1, keepdim=True)) / (history.std(1, keepdim=True) + 1e-6)
    tracking = (outputs - target[:, None]) / (outputs.abs() + 0.1)
    state = torch.cat((obs.flatten(1), inputs.flatten(1), outputs.flatten(1), target), dim=-1)
    return normalized, tracking, state


def rms(delta):
    return delta.square().mean().sqrt().item()


@torch.inference_mode()
def rescaling(out):
    case = 1
    values = data(case, 1)
    u, o, y = parts(values, case)
    window = SPECS[case]["L"]
    indices = np.linspace(split_bounds(len(values))[2] + window, len(values) - 1, 128, dtype=int)
    rows = indices[:, None] + np.arange(-window, 0)
    reference = tuple(torch.from_numpy(a[rows]) for a in (o, u, y)) + (
        torch.full((len(indices), 1), 0.4),
    )
    base_normalized, base_tracking, base_state = features(*reference)
    paths = sorted(ARCHIVE.glob("run_*/girac_actor.pt"))
    if len(paths) != 5:
        raise ValueError(f"expected five retained NNS policy actors: {paths}")
    result = []
    for path in paths:
        actor = GIRACActor(encoder(case), SPECS[case]["u"])
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        actor.eval()
        base_encoded = actor.encoder(base_state)[0]
        base_action = actor(base_state)
        for mode, gain in product(TESTS, INPUT_GAINS):
            normalized, tracking, state = features(*scale_test(*reference, gain, mode))
            encoded = actor.encoder(state)[0]
            action = actor(state)
            result.append(
                dict(
                    case=case,
                    run=path.parent.name,
                    transform=mode,
                    gain=gain,
                    windows=len(indices),
                    normalized_rms=rms(normalized - base_normalized),
                    tracking_feature_rms=rms(tracking - base_tracking),
                    pooled_rms=rms(encoded[:, :-1] - base_encoded[:, :-1]),
                    encoded_rms=rms(encoded - base_encoded),
                    action_rms=rms(action - base_action),
                )
            )
    pd.DataFrame(result).to_csv(out / "representation_diagnostics.csv", index=False)


def load_networks(folder):
    # The archives contain final online networks. Freeze them for the entire audit.
    agent = GIRAC((2, 3, 1), 4, Network(), Training())
    for network, name in [(agent.target_actor, "actor"), (agent.target_robust, "critic_rob")]:
        weights = torch.load(folder / f"girac_{name}.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(weights)
        network.eval().requires_grad_(False)
    return agent


@torch.no_grad()
def physical_grid(actor):
    envs = [copy.copy(PLANT) for _ in STARTS]
    states = np.stack([env.reset(int(start)) for env, start in zip(envs, STARTS)])
    grid = []
    for step in range(PULSE_OFF):
        actions = actor(torch.from_numpy(states)).numpy()
        for j, (env, action) in enumerate(zip(envs, actions)):
            applied = env.command(action)
            if step >= PULSE_ON:
                # Counterfactuals vary the new tap only. All commands and past gains agree.
                successors = [
                    copy.copy(env).advance(applied, gain, False)[0] for gain in INPUT_GAINS
                ]
                grid.append(successors)
            states[j], _ = env.advance(applied, 1.0, False)
            if step >= PULSE_ON:
                np.testing.assert_array_equal(states[j], successors[UNITY])
    return torch.from_numpy(np.asarray(grid))


def compare(folder):
    agent = load_networks(folder)
    grid = physical_grid(agent.target_actor)
    center = grid[:, UNITY, :]
    candidate = agent.perturb(center, PGD_RADIUS)
    with torch.no_grad():
        batch = grid.flatten(0, 1)
        physical = agent.target_robust(batch, agent.target_actor(batch)).reshape(grid.shape[:2])
        pgd = agent.target_robust(candidate, agent.target_actor(candidate)).flatten()

    # State order is four 3-channel observations, four commands, four outputs, setpoint.
    older = [*range(9), 20, 21, 22]
    fixed = [*range(12, 20), 24]
    frozen = fixed + older
    assert torch.equal(grid[:, :, frozen], center[:, None, frozen].expand(-1, len(INPUT_GAINS), -1))
    assert torch.equal(candidate[:, fixed], center[:, fixed])
    scale = center.abs() + 0.1
    excursion = (candidate - center).abs() / scale
    assert excursion.max() <= PGD_RADIUS + 1e-6
    physical_shift = ((grid - center[:, None, :]).abs() / scale[:, None, :]).amax(2)
    distances = ((grid - candidate[:, None, :]).abs() / scale[:, None, :]).amax(2)
    old_shift = excursion[:, older].amax(1)
    assert torch.all(distances.amin(1) >= old_shift - 1e-6)
    frame = pd.DataFrame(
        {
            "run": folder.name,
            "start": np.tile(STARTS, PULSE_OFF - PULSE_ON),
            "step": np.repeat(np.arange(PULSE_ON + 1, PULSE_OFF + 1), len(STARTS)),
            "nominal": physical[:, UNITY].numpy(),
            "physical_min": physical.amin(1).numpy(),
            "pgd": pgd.numpy(),
            "max_physical_shift": physical_shift.amax(1).numpy(),
            "past_shift": old_shift.numpy(),
            "nearest_grid_distance": distances.amin(1).numpy(),
        }
    )
    for index, gain in enumerate(INPUT_GAINS):
        frame[f"q_{gain:.2f}"] = physical[:, index].numpy()
        frame[f"shift_{gain:.2f}"] = physical_shift[:, index].numpy()
    return frame


def summarize_grid(data):
    return pd.Series(
        {
            "windows": len(data),
            "mean_nominal": data.nominal.mean(),
            "mean_physical_min": data.physical_min.mean(),
            "mean_pgd": data.pgd.mean(),
            "mean_physical_minus_nominal": (data.physical_min - data.nominal).mean(),
            "mean_pgd_minus_nominal": (data.pgd - data.nominal).mean(),
            "mean_pgd_minus_physical": (data.pgd - data.physical_min).mean(),
            "pgd_below_physical_fraction": (data.pgd < data.physical_min - 1e-6).mean(),
            "pgd_below_nominal_fraction": (data.pgd < data.nominal - 1e-6).mean(),
            "grid_coverage_fraction": (data.max_physical_shift <= PGD_RADIUS).mean(),
            "maximum_physical_shift": data.max_physical_shift.max(),
            "past_changed_fraction": (data.past_shift > 1e-6).mean(),
            "mean_past_shift": data.past_shift.mean(),
            "past_at_radius_fraction": (data.past_shift >= PGD_RADIUS - 1e-6).mean(),
            "mean_nearest_grid_distance": data.nearest_grid_distance.mean(),
        }
    )


def coverage(out):
    runs = sorted(ARCHIVE.glob("run_*"))
    assert len(runs) == 5
    data = pd.concat([compare(folder) for folder in runs], ignore_index=True)
    assert np.isfinite(data.drop(columns="run")).all().all()
    assert not data.duplicated(["run", "start", "step"]).any()
    assert len(data) == len(runs) * len(STARTS) * (PULSE_OFF - PULSE_ON)
    data.to_csv(out / "windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary = {run: summarize_grid(group) for run, group in data.groupby("run")}
    summary["all"] = summarize_grid(data)
    report = pd.DataFrame(summary)
    report.T.to_csv(out / "reachability.csv", index_label="run")
    print(report.round(6).to_string())


def rollout(template, starts, actor, gain, replay_commands=None):
    environments = [copy.copy(template) for _ in starts]
    states = np.stack([env.reset(int(start)) for env, start in zip(environments, starts)])
    commands = np.empty((STEPS, len(starts), SPECS[1]["u"]), dtype=np.float32)
    rows = []
    with torch.inference_mode():
        for step in range(STEPS):
            shifted = PULSE_ON <= step < PULSE_OFF
            physical_gain = gain if shifted else 1.0
            if replay_commands is None:
                actions = actor(torch.from_numpy(states)).numpy()
                applied = [env.command(action) for env, action in zip(environments, actions)]
            else:
                applied = replay_commands[step]

            for i, (env, command) in enumerate(zip(environments, applied)):
                prior_gain = env.previous_gain
                states[i], metrics = env.advance(
                    command,
                    physical_gain,
                    check_bound=replay_commands is None and shifted and gain != 1.0,
                )
                commands[step, i] = env.U[-1]
                rows.append(
                    dict(
                        start=int(starts[i]),
                        step=step,
                        physical_gain=physical_gain,
                        previous_gain=prior_gain,
                        **metrics,
                    )
                )
    if replay_commands is not None:
        np.testing.assert_array_equal(commands, replay_commands)
    return commands, pd.DataFrame(rows)


def intervals(difference):
    mean = difference.mean()
    half_width = student_t.ppf(0.975, len(difference) - 1) * difference.sem()
    return float(mean), float(mean - half_width), float(mean + half_width)


def replay_scores(data, target):
    shifted = data.query("@PULSE_ON <= step < @PULSE_OFF").copy()
    shifted["target_error"] = (shifted.output - target).abs()
    shifted["nominal_deviation"] = (shifted.output - shifted.nominal_output).abs()
    by_run = shifted.groupby(["gain", "checkpoint", "control"])[
        ["target_error", "nominal_deviation"]
    ].mean()
    rows = []
    for gain in GAINS:
        values = by_run.loc[gain].unstack("control")
        mae_feedback = values.target_error.feedback
        mae_replay = values.target_error.replay
        deviation_feedback = values.nominal_deviation.feedback
        deviation_replay = values.nominal_deviation.replay
        mae, mae_low, mae_high = intervals(mae_feedback - mae_replay)
        deviation, deviation_low, deviation_high = intervals(deviation_feedback - deviation_replay)
        pulse = shifted.loc[shifted.gain == gain]
        feedback = pulse.loc[pulse.control == "feedback"]
        replay = pulse.loc[pulse.control == "replay"]
        rows.append(
            dict(
                gain=gain,
                feedback_mae=mae_feedback.mean(),
                replay_mae=mae_replay.mean(),
                mae_reduction_pct=100 * (1 - mae_feedback.mean() / mae_replay.mean()),
                mae_delta=mae,
                mae_ci_low=mae_low,
                mae_ci_high=mae_high,
                feedback_nominal_deviation=deviation_feedback.mean(),
                replay_nominal_deviation=deviation_replay.mean(),
                nominal_deviation_reduction_pct=100
                * (1 - deviation_feedback.mean() / deviation_replay.mean()),
                nominal_deviation_delta=deviation,
                nominal_deviation_ci_low=deviation_low,
                nominal_deviation_ci_high=deviation_high,
                max_normalized_residual=feedback.residual.max(),
                max_normalized_bound=feedback.bound.max(),
                pgd_coverage=(feedback.residual <= PGD_RADIUS).mean(),
                feedback_magnitude_max=feedback.magnitude.max(),
                feedback_rate_max=feedback.rate.max(),
                replay_magnitude_max=replay.magnitude.max(),
                replay_rate_max=replay.rate.max(),
            )
        )
    return pd.DataFrame(rows)


def replay(out):
    template = PLANT
    starts = STARTS
    checkpoints = sorted(ARCHIVE.glob("run_*/girac_actor.pt"))
    if len(checkpoints) < 2:
        raise FileNotFoundError(f"Archived NNS actors unavailable: {ARCHIVE}")
    batches = []
    for checkpoint in checkpoints:
        actor = GIRACActor(encoder(1), SPECS[1]["u"])
        actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        actor.eval()
        nominal_commands, nominal = rollout(template, starts, actor, gain=1.0)
        for gain in GAINS:
            for control, replay in (("feedback", None), ("replay", nominal_commands)):
                _, result = rollout(template, starts, actor, gain, replay_commands=replay)
                np.testing.assert_array_equal(result[["start", "step"]], nominal[["start", "step"]])
                before_pulse = result.step < PULSE_ON
                np.testing.assert_array_equal(
                    result.output[before_pulse], nominal.output[before_pulse]
                )
                switched_on = result.step == PULSE_ON
                switched_off = result.step == PULSE_OFF
                assert (result.physical_gain[switched_on] == gain).all()
                assert (result.previous_gain[switched_on] == 1.0).all()
                assert (result.physical_gain[switched_off] == 1.0).all()
                assert (result.previous_gain[switched_off] == gain).all()
                batches.append(
                    result.assign(
                        checkpoint=checkpoint.parent.name,
                        gain=gain,
                        control=control,
                        nominal_output=nominal.output,
                    )
                )
        print(f"Verified {checkpoint.parent.name}", flush=True)

    data = pd.concat(batches, ignore_index=True)
    summary = replay_scores(data, template.target)
    data.to_csv(
        out / "trajectories.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    summary.to_csv(out / "replay.csv", index=False)

    print(summary[["gain", "feedback_mae", "replay_mae", "mae_reduction_pct"]].round(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "scores")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    rescaling(args.out)
    coverage(args.out)
    replay(args.out)


if __name__ == "__main__":
    main()
