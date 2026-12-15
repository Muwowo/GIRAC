"""Check Figure 5 and the continuous one-step gain bound from recorded commands."""

from experiments import NNS
import numpy as np
import pandas as pd

GRID = np.array([0.70, 0.85, 1.00, 1.15, 1.30])
KEYS = ["run", "start", "step"]
SHIFT = [f"shift_{rho:.2f}" for rho in GRID]


def successor(history, command, previous, gains):
    """Evaluate the nonlinear test process in float64 with the delayed gain fixed at one."""
    # Histories are newest first. Columns are the three measurements and the output.
    q, r, s, y = history.transpose(2, 0, 1)
    a, b, c = (v[:, :1] for v in (q, r, s))
    u, v = (command[:, :, None] * gains).transpose(1, 0, 2)
    p1, p2 = previous[:, :1], previous[:, 1:]
    h1 = (q @ [0.40, 0.12, 0.08, 0.05])[:, None] + 0.10 * b + 0.08 * np.tanh(p1)
    h2 = (r @ [0.38, 0.12, 0.08, 0.05])[:, None] + 0.06 * np.tanh(p2)
    h3 = (s @ [0.36, 0.12, 0.08, 0.05])[:, None] + 0.10 * np.tanh(a * b)
    m1 = (h1 + 0.15 * np.tanh(u)).clip(-0.95, 0.95)
    m2 = (h2 + 0.12 * np.tanh(a * u) + 0.10 * np.tanh(v)).clip(-0.95, 0.95)
    m3 = (h3 + 0.08 * np.tanh(u + v) + 0.06 * a * np.tanh(v)).clip(-0.95, 0.95)
    out = (
        (y @ [0.38, 0.12, 0.08, 0.05])[:, None]
        + 0.10 * m1
        + 0.06 * a
        + 0.08 * m2
        + 0.05 * b
        + 0.06 * m3
        + 0.04 * c
        + 0.05 * np.tanh(u)
        + 0.04 * np.tanh(v)
    )
    return np.stack([m1, m2, m3, out.clip(-2.5, 2.5)], axis=-1)


def constants():
    # The maximum of z/(1+z^2/2)^2 on z >= 0 occurs at sqrt(2/3).
    z = np.sqrt(2 / 3)
    C = z / (1 + z * z / 2) ** 2 / GRID[0]
    slope = np.array([0.15, 0.12 + 0.10, 0.08 + 0.06 * 0.95])
    channels = np.r_[slope, slope @ [0.10, 0.08, 0.06] + 0.05 + 0.04]
    np.testing.assert_allclose(channels, [0.15, 0.22, 0.137, 0.13082], atol=1e-15, rtol=0)
    gain_slope = C * channels.max() / 0.10
    h = np.diff(GRID).max() / 2
    np.testing.assert_allclose(
        [C, gain_slope, h], [9 * z / (16 * 0.70), 2.2 * C, 0.075], atol=1e-14, rtol=0
    )
    upper = 0.0866 + gain_slope * h
    assert upper < 0.195 < 0.20
    print(
        f"C={C:.10f}, scaled gain slope <= {gain_slope:.10f}, grid radius={h:.3f}, upper={upper:.10f}"
    )
    return C * channels, gain_slope * h


def verify():
    slopes, allowance = constants()
    record = pd.read_csv(NNS.parent / "case1_wc_1.csv", index_col=0)
    assert list(record) == ["u1", "u2", "o1", "o2", "o3", "y1"]
    cols = KEYS + ["cohort", "method", "gain", "output", "u1", "u2"]
    raw = pd.read_csv(NNS / "traces.csv.gz", dtype={"run": str}, usecols=cols)
    nominal = (
        raw.query("cohort=='archive' and method=='GIRAC' and gain==1").set_index(KEYS).sort_index()
    )
    units = nominal.index.droplevel("step").unique()
    assert len(units) == 25
    starts = units.get_level_values("start").to_numpy()
    assert set(starts) == {3754, 4065, 4376, 4687, 4999}
    assert units.get_level_values("run").nunique() == 5
    timeline = pd.MultiIndex.from_tuples(
        [(r, s, i) for r, s in units for i in range(1, 201)], names=KEYS
    )
    pd.testing.assert_index_equal(nominal.index, timeline)
    # The archived simulator stores its initial measurements and commands in float32.
    init = record.to_numpy()[starts[:, None] - np.arange(1, 5)].astype(np.float32).astype(float)
    hist = init[:, :, 2:].copy()
    previous = init[:, 0, :2].clip(-1, 1)
    commands = nominal[["u1", "u2"]].to_numpy().reshape(25, 200, 2)
    output = nominal.output.to_numpy().reshape(25, 200)
    dense = np.linspace(GRID[0], GRID[-1], 241)
    np.testing.assert_allclose(dense[::60], GRID, atol=1e-15, rtol=0)
    observed = []
    errors = []
    for i in range(150):
        command = commands[:, i]
        assert abs(command).max() <= 1 and abs(command - previous).max() <= 0.100001
        gains = dense if i >= 50 else np.array([1.0])
        x = successor(hist, command, previous, gains)
        center = x[:, len(gains) // 2]
        errors.append(abs(center[:, 3] - output[:, i]).max())
        if i >= 50:
            assert abs(hist[:, 0, 0]).max() <= 0.95
            diff = abs(np.diff(x, axis=1))
            assert (diff <= np.diff(gains)[None, :, None] * slopes + 1e-13).all()
            distance = (abs(x - center[:, None]) / (abs(center[:, None]) + 0.1)).max(axis=2)
            observed.append(distance[:, ::60])
            assert (distance.max(axis=1) <= distance[:, ::60].max(axis=1) + allowance).all()
        # Advance only the nominal trajectory. Counterfactuals do not enter later histories.
        hist = np.concatenate([center[:, None], hist[:, :3]], axis=1)
        previous = command
    assert max(errors) < 1e-6
    index = pd.MultiIndex.from_tuples(
        [(r, s, i) for r, s in units for i in range(51, 151)], names=KEYS
    )
    replay = pd.DataFrame(np.stack(observed, axis=1).reshape(-1, 5), columns=SHIFT, index=index)
    stored = pd.read_csv(NNS / "windows.csv.gz")
    stored = stored.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(stored.index, replay.index)
    np.testing.assert_allclose(
        stored.max_physical_shift, stored[SHIFT].max(axis=1), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(replay, stored[SHIFT], atol=1e-6, rtol=0)
    highest = replay.max(axis=1)
    assert highest.idxmax() == stored.max_physical_shift.idxmax()
    assert highest.max() < 0.0866 and stored.max_physical_shift.max() < 0.0866
    assert (highest + allowance < 0.195).all()
    print(
        f"Matched {len(stored)} histories and {replay.size} grid points. "
        f"Max difference {abs(replay - stored[SHIFT]).to_numpy().max():.3g}."
    )
    print(
        f"Maximum at {highest.idxmax()}: replay {highest.max():.10f}, "
        f"archived {stored.max_physical_shift.max():.10f}."
    )


if __name__ == "__main__":
    verify()
