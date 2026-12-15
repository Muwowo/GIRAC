# Experiments

All commands run from the repository root after [installation](../README.md#quick-start). Reference data live under `data/`. Generated files go to `runs/`.

| Experiment | Paper | Guide |
| --- | --- | --- |
| Nonlinear numerical system | Table 1, Figures 4–9, 13 and Table B.1 | [Training and evaluation](nns/README.md) |
| Steam generator | Tables 2–3, Figures 10–13 and Table B.1 | [Forecasts and control](steam/README.md) |
| Sintering | Table 4 and Figure 14 | [Operating ranges](../data/README.md#sintering) |

## Rebuild the results

```bash
python -m experiments.tables
python -m experiments.fetch traces
python -m experiments.scores
python -m experiments.figures
```

`scores` reconstructs the 868 rows in [Supplementary Data S1](../data/scores.csv) from trial summaries and trajectories. `figures` writes eleven PDF plots to `runs/figures/`. Figure 7 uses Gaussian smoothing (σ = 20 samples) separately before, during and after the pulse. All scores use the original samples.

## Run the frozen policies

```bash
python -m experiments.fetch nns steam
python -m experiments.steam.prepare
python -m experiments.nns.pulses
python -m experiments.nns.pulses --extended
python -m experiments.steam.evaluate --extended
python -m experiments.scores --from-runs
```

The last command compares the freshly computed scores against the reference CSV. The extended runs include CHAIN and AQ-TD3. For the paired radius comparison, run `python -m experiments.nns.ablation` and `python -m experiments.steam.paired`.

## Check the trajectories

With all three archives installed, the following checks cover the nonlinear dynamics, the continuous gain bound in Appendix A, and the steam forecasts and control trials.

```bash
python -m experiments.nns.check
python -m experiments.gain_interval
python -m experiments.steam.forecast --check
python -m experiments.steam.evaluate --extended --check
python -m experiments.steam.paired --check
```

## Downloads

`python -m experiments.fetch` installs all three [release archives](https://github.com/Muwowo/GIRAC/releases/tag/v0.2.0) and verifies SHA-256 checksums. To use local ZIP files, run `python -m experiments.fetch --from-dir /path/to/archives`. The steam source record is fetched separately by [prepare](steam/README.md#data).

| Bundle | Download | Contents |
| --- | ---: | --- |
| `nns` | 45 MiB | Simulator, transfer and direct policies, critics for the coverage study and training records |
| `steam` | 19 MiB | Recurrent and linear process models, controllers and paired training branches |
| `traces` | 38 MiB | Stepwise nonlinear trials, command replay, coverage and drum levels |

## Tests

```bash
python -m pip install -c constraints.txt -e '.[experiments,test]'
python -m pytest -q
```

The tests use the checked-in data. No release files or network connection are needed after installation.
