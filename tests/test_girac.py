import numpy as np
import pytest
import torch

from experiments import ROOT
from experiments.nns.plant import PulseEnv
from girac.agent import GIRAC, Network, Training
from girac.config import Config
from girac.device import select_device


def test_training_schedules():
    direct = Config.load(ROOT / "configs/nns_exact.json").training
    transfer = Config.load(ROOT / "configs/nns_reported.json").training
    assert direct == Training()
    assert direct.schedule(74) == transfer.schedule(74) == (0, 0)
    assert direct.schedule(75) == pytest.approx((0.01, 0.016))
    assert transfer.schedule(75) == direct.schedule(99) == (0.25, 0.4)


def test_pgd_mask_and_update():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    network = Network(d_model=8, n_heads=2, n_layers=1, ffn_dim=16, hidden_size=16)
    agent = GIRAC((2, 3, 1), 4, network, Training(batch_size=4))
    x = torch.randn(4, 25)
    delta = agent.perturb(x, 0.25) - x
    assert torch.all(delta.abs() <= 0.25 * (x.abs() + 0.1) + 1e-6)
    assert torch.count_nonzero(delta) > 0
    assert not torch.any(delta[:, 12:20])
    assert not torch.any(delta[:, -1])
    assert torch.equal(agent.perturb(x, 0), x)
    for row in x.numpy():
        agent.replay.append((row, np.zeros(2), 0.1, row, False))
    for episode in [0, 99]:
        previous = [p.detach().clone() for p in agent.target_actor.parameters()]
        agent.update(episode)
        for old, actor, target in zip(
            previous, agent.actor.parameters(), agent.target_actor.parameters()
        ):
            torch.testing.assert_close(target, 0.995 * old + 0.005 * actor)


def test_delayed_input_gain():
    env = PulseEnv(1, split="test")
    env.reset(3754)
    previous = env.U[-1].copy()
    current = env.command(np.zeros(2))
    baseline, _ = env.transition(current, 1.0, 1.0)
    delayed, _ = env.transition(current, 1.0, 1.30)
    expected = np.array([0.08, 0.06]) * (np.tanh(1.30 * previous) - np.tanh(previous))
    np.testing.assert_allclose((delayed - baseline)[:2], expected, atol=1e-7)
    np.testing.assert_array_equal(env.U[-1], previous)


@pytest.mark.parametrize(
    "cuda,metal,expected", [(True, True, "cuda:0"), (False, True, "mps"), (False, False, "cpu")]
)
def test_device_priority(monkeypatch, cuda, metal, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: metal)
    assert str(select_device()) == expected
    assert str(select_device("cpu")) == "cpu"
