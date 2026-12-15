import random

import numpy as np
import pandas as pd
import torch

from experiments import ROOT
from girac.agent import Network
from girac.data import Scale, series_parts

SPECS = {
    1: dict(name="nns", u=2, o=3, y=1, L=4),
    2: dict(name="steam", u=4, o=3, y=1, L=4),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_weights(path, case):
    if not path.is_file():
        name = SPECS[case]["name"]
        raise FileNotFoundError(
            f"Missing {path}. To use saved weights run python -m experiments.fetch {name}."
        )
    return torch.load(path, weights_only=True, map_location="cpu")


def data_dir(case):
    return ROOT / "data" / SPECS[case]["name"]


def dimensions(case):
    spec = SPECS[case]
    return spec["u"], spec["o"], spec["y"]


def split_bounds(n):
    return 0, int(0.60 * n), int(0.75 * n), n


def raw_frame(case, wc):
    folder = data_dir(case)
    if case == 1:
        return pd.read_csv(folder / f"case1_wc_{wc}.csv", index_col=0)
    path = folder / f"steamgen_wc_{wc}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run python -m experiments.steam.prepare.")
    return pd.read_csv(path)


def data(case, wc):
    record = raw_frame(case, wc).to_numpy()
    if case == 2:
        source = record if wc == 1 else raw_frame(case, 1).to_numpy()
        stop = split_bounds(len(source))[1]
        record = Scale.from_source(source[:stop], "minmax").apply(record)
    return record.astype(np.float32)


def parts(values, case):
    return series_parts(values, dimensions(case))


def encoder(case):
    return Network().encoder(dimensions(case), SPECS[case]["L"])
