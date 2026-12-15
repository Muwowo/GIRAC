"""Target and critic-loss rules for the TD3 comparisons."""

import torch
from torch.nn import functional as F

METHODS = ("SWTD3", "VI-TD3")
EXTENDED = ("CHAIN", "AQ-TD3")


def target_value(method, first, second, index, count):
    minimum = torch.minimum(first, second)
    if method != "SWTD3":
        return minimum
    if not 0 <= index < count:
        raise ValueError((method, index, count))
    # SWTD3 draws a single mixing weight for the entire minibatch.
    lower = 0.5 - 0.45 * index / count
    beta = first.new_empty(()).uniform_(lower, 0.5)
    return beta * minimum + (1 - beta) * first


def value_loss(prediction, target, method, index=0, count=1801):
    if method == "VI-TD3":
        tau = 0.75
    elif method == "AQ-TD3":
        tau = 0.80 - 0.30 * index / max(count - 1, 1)
    elif method == "CHAIN":
        return (target - prediction).square().mean()
    else:
        return F.mse_loss(prediction, target)
    delta = target - prediction
    return (torch.where(delta > 0, tau, 1 - tau) * delta.square()).mean()
