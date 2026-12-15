# GIRAC

**Gain-Invariant Robust Actor–Critic** for industrial process control under varying actuator gains.

GIRAC reads a short history of measurements, commands and tracking errors. A nominal critic learns from the recorded transitions. A second critic evaluates perturbations to the measurement history. At deployment, only the actor runs.

[Experiments](experiments/README.md) · [Scores](data/scores.csv) · [Pretrained models](https://github.com/Muwowo/GIRAC/releases/tag/v0.2.0) · [Custom processes](docs/process.md)

![GIRAC feedback and nominal command replay across four actuator gains](docs/feedback.png)

*Feedback versus replay on the nonlinear process. Both trials start from the same history. The dashed vertical lines mark the gain change and recovery. Bars show mean absolute departures from the unit-gain output during the pulse.*

## Quick start

Use Python 3.13 to reproduce the CPU experiments. Run the commands from the repository root.

```bash
git clone https://github.com/Muwowo/GIRAC.git
cd GIRAC
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e '.[experiments]'
python -m experiments.tables
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. The last command builds Tables 1–4 and B.1 from the included data and writes CSV files to `runs/tables/`. It needs no model download.

### Evaluate a trained controller

```bash
python -m experiments.fetch nns
python -m experiments.nns.pulses --cohort archive --method GIRAC
```

This runs the five transferred policies on the nonlinear process equations. For each starting history, the controller sees four gain pulses and a unit-gain reference. The reference mean deviation is **0.0253** and the tracking MAE is **0.0413**. Per-trial scores and trajectories go to `runs/nns/selection/`.

### Train a new controller

```bash
python -m experiments.shared.train_matched --case nns --mode GIRAC --seed 17 --device cpu
python -m experiments.nns.pulses --cohort matched --method GIRAC --run 17 --policies runs/nns/policies
```

This example trains directly on the equations. For the fitted-simulator protocol in Table 1, see [NNS transfer](experiments/nns/README.md). Training defaults to `cuda:0`, then `mps`, then `cpu`. The paper's pulse evaluations run on CPU.

## Repository

```text
girac/               Encoder, actor, critics, training and process interface
configs/             Process definitions and training schedules
experiments/
  shared/            Training loops and matched baselines
  nns/               Simulator transfer, direct training and gain tests
  steam/             Forecasting, drum-level control and paired training
  sintering/         Operating ranges and feasible command changes
  tables.py          Paper tables
  figures.py         Figures 4–14
  scores.py          Per-policy scores
data/                Process records, trial summaries and supplementary scores
tests/               Training, dynamics and scoring checks
```

[Reproduce the experiments](experiments/README.md) for *Dual-critic reinforcement learning for robust control of industrial processes under varying actuator gains*. See the [data guide](data/README.md) for sources, file formats and metrics.

## License

The software is released under the [Mulan Permissive Software License, Version 2](LICENSE). The steam generator record is distributed by [DaISy, KU Leuven](https://homes.esat.kuleuven.be/~tokka/daisydata.html).
