"""Evaluation protocols for actuator gain changes."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
NNS = DATA / "nns" / "scores"
STEAM = DATA / "steam" / "results"
