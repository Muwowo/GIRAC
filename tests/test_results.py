import numpy as np
import pandas as pd

from experiments import DATA
from experiments.figures import smooth_deviation
from experiments.tables import build


def test_scores():
    scores = pd.read_csv(DATA / "scores.csv", dtype={"run": str})
    assert len(scores) == 868
    assert not scores.duplicated(["experiment", "method", "run", "gain"]).any()
    assert set(scores.gain) == {0.7, 0.85, 1.15, 1.3}
    tables = build()
    assert tables["table_1"].shape == (9, 7)
    assert tables["table_3a"].shape == tables["table_3b"].shape == (7, 8)
    assert round(tables["table_1"].loc["GIRAC", "deviation"], 4) == 0.0253
    assert round(tables["table_3a"].loc["GIRAC", "mae"], 4) == 0.0852
    assert round(tables["table_3b"].loc["GIRAC", "mae"], 4) == 0.0873
    assert round(tables["table_2"].loc["GRU ensemble", "WC2_25step"], 4) == 0.0469
    totals = tables["table_4"][["inside", "moves", "feasible"]].sum()
    assert totals.tolist() == [951, 977, 922]
    intervals = tables["table_b1"]
    np.testing.assert_allclose(intervals.GIRAC - intervals.zero, intervals.difference)


def test_smoothing_keeps_pulse_boundaries():
    pulse = np.r_[np.zeros(50), np.ones(100), np.zeros(50)]
    np.testing.assert_allclose(smooth_deviation(pulse), pulse)
    changes = np.random.default_rng(17).random(200)
    edges = [0, 49, 50, 149, 150, 199]
    np.testing.assert_array_equal(smooth_deviation(changes)[edges], changes[edges])
