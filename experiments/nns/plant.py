"""Two-tap input gains on the WC1 equations."""

import numpy as np

from experiments.shared.environments import ControlEnv
from experiments.shared.policies import starts_for

PULSE_ON, PULSE_OFF = 50, 150
STATE_OFFSET = 0.1
NUMERICAL_TOLERANCE = 1e-6


class PulseEnv(ControlEnv):
    def reset(self, idx):
        state = super().reset(idx=idx)
        self.previous_gain = 1.0
        return state

    def transition(self, applied, gain, previous_gain):
        # The delayed tap keeps the gain at issuance.
        previous_controls, previous_setting = self.U, self.input_gain
        if previous_gain != gain:
            self.U = self.U.astype(float)
            self.U[-1] *= previous_gain / gain
        self.input_gain = gain
        try:
            return self.exact(applied)
        finally:
            self.U, self.input_gain = previous_controls, previous_setting

    def command(self, action):
        desired = self.lo + (np.clip(action, -1, 1) + 1.0) * 0.5 * (self.hi - self.lo)
        return np.clip(
            self.U[-1] + np.clip(desired - self.U[-1], -self.du, self.du), self.lo, self.hi
        )

    def advance(self, applied, gain, check_bound):
        previous = self.U[-1]
        movement = float(np.max(np.abs(applied - previous)))
        if (
            np.max(np.abs(applied)) > self.hi + NUMERICAL_TOLERANCE
            or movement > self.du + NUMERICAL_TOLERANCE
        ):
            raise AssertionError("Applied command exceeded the NNS magnitude or rate limit")
        observation, output = self.transition(applied, gain, self.previous_gain)
        if not np.isfinite(observation).all() or not np.isfinite(output).all():
            raise FloatingPointError("Nonfinite NNS transition")

        residual, bound = np.nan, np.nan
        if check_bound:
            nominal_o, nominal_y = self.transition(applied, 1.0, 1.0)
            baseline = np.concatenate((nominal_o, nominal_y)).astype(float)
            actual = np.concatenate((observation, output)).astype(float)
            scale = np.abs(baseline) + STATE_OFFSET
            component_residuals = np.abs(actual - baseline) / scale
            component_bounds = (
                gain_bound(float(self.O[-1, 0]), applied, previous, gain, self.previous_gain)
                / scale
            )
            if (component_residuals > component_bounds + NUMERICAL_TOLERANCE).any():
                raise AssertionError(
                    "Observed measurement residual exceeded the componentwise bound"
                )
            residual = float(component_residuals.max())
            bound = float(component_bounds.max())

        self.O = np.concatenate((self.O[1:], observation[None]))
        self.Y = np.concatenate((self.Y[1:], output[None]))
        self.U = np.concatenate((self.U[1:], applied[None]))
        self.previous_gain = gain
        return self.state(), dict(
            output=float(output[0]),
            command_1=float(applied[0]),
            command_2=float(applied[1]),
            magnitude=float(np.max(np.abs(applied))),
            rate=movement,
            residual=residual,
            bound=bound,
        )


def gain_bound(o1, applied, previous, gain, previous_gain):
    """Componentwise WC1 bounds relative to unity gain at the same history."""
    a, b = abs(gain - 1.0), abs(previous_gain - 1.0)
    u1, u2 = (float(v) for v in applied)
    p1, p2 = (float(v) for v in previous)
    observation_bound = np.array(
        [
            0.15 * a * abs(u1) + 0.08 * b * abs(p1),
            0.12 * a * abs(o1 * u1) + 0.10 * a * abs(u2) + 0.06 * b * abs(p2),
            0.08 * a * abs(u1 + u2) + 0.06 * a * abs(o1 * u2),
        ]
    )
    output_bound = observation_bound @ np.array([0.10, 0.08, 0.06])
    output_bound += a * (0.05 * abs(u1) + 0.04 * abs(u2))
    return np.append(observation_bound, output_bound)


PLANT = PulseEnv(1, split="test")
STARTS = starts_for(PLANT)
