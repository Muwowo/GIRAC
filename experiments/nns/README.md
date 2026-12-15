# Nonlinear process

Run these commands from the repository root. For the archived numerical comparison, use Python 3.13 and CPU inference. Python 3.13 provides fused multiply-add for the plant equations, keeping the order of rounding independent of the BLAS library.

```sh
python -m experiments.fetch nns traces
python -m experiments.nns.pulses --cohort archive --method GIRAC
```

This evaluates five transferred policies. The four non-unit pulses give a mean tracking MAE of **0.0413** and a mean absolute departure from the corresponding unit-gain output of **0.0253**. A filtered run writes to `runs/nns/selection/`. Full runs write to `runs/nns/scores/`.

## Experiments

| Command | Result |
| --- | --- |
| `python -m experiments.nns.generate` | Regenerate the three synthetic records and check each channel against the CSV files. |
| `python -m experiments.nns.pulses` | Evaluate all 101 main policies. |
| `python -m experiments.nns.pulses --extended` | Evaluate CHAIN and AQ-TD3 separately. |
| `python -m experiments.nns.diagnostics` | Rescale measurements, compare PGD with the physical successor grid, and replay unit-gain commands. |
| `python -m experiments.nns.ablation` | Compare direct training with and without target perturbations in five paired runs. |
| `python -m experiments.nns.check` | Propagate the archived commands through an independent implementation of the equations. |
| `python -m experiments.nns.commands` | Check frozen-policy requests, applied commands, movements, outputs and rewards against the main traces. |
| `python -m experiments.gain_interval` | Check the continuous one-step bound over input gains from 0.70 to 1.30. |

Each trial starts with four samples preceding row 3754, 4065, 4376, 4687 or 4999 of WC1 (zero-based). Both gains change together during steps 51–150. The delayed input keeps the gain in effect when its command was issued. Steps 151–200 measure recovery.

## Train a policy

**Simulator transfer** (`archive`). Policies train on a fitted GRU cascade and transfer to the nonlinear equations. In the fitting records, observations respond to inputs one step later than in the test equations.

```sh
python -m experiments.nns.train_transfer --method GIRAC --seed 17 --epsilon-max 0.20 --device cpu
python -m experiments.nns.pulses --cohort archive --method GIRAC --transfer runs/nns/transfer
```

Use `--refit` to fit both GRUs from WC1, or `--simulator PATH` to supply a different cascade. The default loads the released simulator. The actor and critics switch to the full robust schedule after 75 nominal episodes.

In the release, GIRAC runs 00 and 02 use a radius of 0.20. Runs 05, 07 and 08 use 0.25. Runs 02 and 05 share their first 75 episodes. The sensitivity analysis in `distinct_prefix.csv` averages those two branches before averaging over histories.

The original seven transfer methods kept five policies each by training return. Their folder names identify the retained policies. For a new training job, `--run-id` sets the output folder and `--seed` controls initialization. Use the released weights to replay a specific retained policy. SWTD3, VI-TD3, CHAIN and AQ-TD3 use their final actors at seeds 17, 117, 217, 317 and 417.

**Direct training** (`matched`). All methods share the history encoder architecture. They train on the WC1 equations and use final actors at seeds 17 through 717 in increments of 100.

```sh
python -m experiments.shared.train_matched --case nns --mode GIRAC --seed 17 --device cpu
python -m experiments.nns.pulses --cohort matched --method GIRAC --policies runs/nns/policies
python -m experiments.shared.train_matched --case nns --mode GIRAC-clean-target --seed 17 --device cpu
python -m experiments.nns.ablation --policies runs/nns/policies --seeds 17
```

See the [data layout](../../data/nns/README.md) for the column definitions and aggregation order.
