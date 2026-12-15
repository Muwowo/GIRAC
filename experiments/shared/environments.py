"""Training dynamics and bounded control for the two source processes."""

from pathlib import Path

import numpy as np

from girac.simulation import nonlinear_transition
from girac.surrogate import Surrogate

from .common import SPECS, data, data_dir, dimensions, load_weights, parts, split_bounds
from .policies import STEPS

NNS_GAINS = ((1.0, 1.0, 1.0, 1.0), (1.15, 1.10, 0.85, 1.25), (1.30, 1.20, 0.70, 1.50))


class ControlEnv:
    def __init__(
        self,
        case,
        wc=1,
        model_seed=17,
        split="train",
        shift="none",
        severity=1.0,
        horizon=STEPS,
        models=None,
    ):
        if shift != "none" and (case != 1 or shift != "input_gain"):
            raise ValueError(f"Unsupported dynamics shift: {shift}")
        self.case, self.wc = case, wc
        self.a = data(case, wc)
        self.split, self.horizon = split, horizon
        self.spec = SPECS[case]
        self.L = self.spec["L"]
        self.action_dim = self.spec["u"]
        self.state_dim = self.L * sum(dimensions(case)) + 1
        self.hi, self.du = 1.0, 0.1
        if case == 1:
            self.lo = -1.0
            self.target = (0.4, 0.78, 1.75)[wc - 1]
            self.input_gain = severity if shift == "input_gain" else NNS_GAINS[wc - 1][2]
        else:
            self.lo, self.target = 0.0, 0.5
            folder = Path(models) if models is not None else data_dir(case) / "models"
            path = folder / f"surrogate_case2_wc{wc}_seed{model_seed}.pt"
            self.model = Surrogate.create(dimensions(case))
            self.model.load_weights(load_weights(path, case))

    def reset(self, rng=None, idx=None):
        if idx is None:
            bounds = split_bounds(len(self.a))
            i = {"train": 0, "val": 1, "test": 2}[self.split]
            rng = rng or np.random.default_rng(17)
            idx = int(rng.integers(bounds[i] + self.L, bounds[i + 1]))
        if not self.L <= idx < len(self.a):
            raise IndexError(f"Invalid history endpoint: {idx}")
        u, o, y = parts(self.a[idx - self.L : idx], self.case)
        self.U = np.clip(u, self.lo, self.hi)
        self.O, self.Y = o.copy(), y.copy()
        self.t = 0
        return self.state()

    def state(self):
        history = self.O.ravel(), self.U.ravel(), self.Y.ravel(), [self.target]
        return np.concatenate(history).astype(np.float32)

    def exact(self, command):
        ro, ry, _, coupling = NNS_GAINS[self.wc - 1]
        gains = ro, ry, self.input_gain, coupling
        return nonlinear_transition(self.U, self.O, self.Y, command, gains)

    def step(self, action):
        desired = self.lo + (np.clip(action, -1, 1) + 1) * 0.5 * (self.hi - self.lo)
        previous = self.U[-1]
        delta = np.clip(desired - previous, -self.du, self.du)
        u = np.clip(previous + delta, self.lo, self.hi)
        if self.case == 1:
            o, y = self.exact(u)
        else:
            o, y = self.model(self.U, self.O, self.Y, u)
        error = float(y[0] - self.target)
        violation = np.maximum(0, o - 1) + np.maximum(0, self.lo - o)
        reward = -20 * error**2 - 2 * np.sum(np.abs(u - previous)) - 50 * violation.sum()
        finite = bool(np.max(np.abs(o)) < 1e6 and abs(error) < 1e6)
        self.U = np.concatenate((self.U[1:], u[None]))
        self.O = np.concatenate((self.O[1:], o[None]))
        self.Y = np.concatenate((self.Y[1:], y[None]))
        self.t += 1
        done = self.t >= self.horizon or not finite
        return self.state(), float(reward), done, {"error": error, "finite": finite}
