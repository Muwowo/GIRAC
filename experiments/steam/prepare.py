"""Build the two operating conditions from DaISy dataset 98-003."""

import argparse
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from . import DATA

URL = "https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/steamgen.dat.gz"
SHA256 = "7f1e66031197c9502c7c7583b313b6349b7da678644410f4902d18b743eabc23"
COLUMNS = ["u1", "u2", "u3", "u4", "o1", "o2", "o3", "y1"]


def prepare(source=None):
    if source is None:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
    else:
        payload = Path(source).read_bytes()
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Expected the original DaISy 98-003 steamgen.dat record.")

    raw = pd.read_csv(BytesIO(payload), header=None, sep="\t")
    series = raw.to_numpy()[:, [1, 2, 3, 4, 5, 6, 8, 7]]
    if series.shape != (9600, 8) or not np.isfinite(series).all():
        raise ValueError("Invalid steam generator record.")
    source, target = np.split(series, 2)
    target[:, :4] *= 1.20
    target[:, 4:] += pd.read_csv(DATA / "wc2_noise.csv.gz").to_numpy()
    for wc, values in enumerate((source, target), start=1):
        path = DATA / f"steamgen_wc_{wc}.csv"
        pd.DataFrame(values, columns=COLUMNS).to_csv(path, index=False)
        print(f"{path.name}: {len(values)} samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, nargs="?", help="Local steamgen.dat or steamgen.dat.gz"
    )
    prepare(parser.parse_args().source)
