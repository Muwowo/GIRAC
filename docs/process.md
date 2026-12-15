# Train on your own records

Use `python -m pip install -e .` for the standalone controller. The process interface needs only NumPy and PyTorch. Python 3.11 or later is supported. For GPU training, select a compatible [PyTorch build](https://pytorch.org/get-started/locally/).

## Input format

Copy [process_example.json](../configs/process_example.json) and place one chronological CSV per condition under `data/local/`. Paths are relative to the configuration file. The first condition supplies the training data.

- Set `dimensions` to the counts of manipulated inputs, observations and controlled outputs, in that order.
- Name columns `u1,…,uM`, `o1,…,oN` and `y1,…,yP`. Optional numeric `time` values must increase strictly.
- Record each input on the row it drives. Each fit, validation and test block must be longer than the history window.
- With `source_minmax`, express targets and bounds on the scale fitted to the source training block. Divide slew limits by each input span. Use `identity` for records in controller coordinates.

## Fit and evaluate

```bash
python -m girac fit --config configs/process_example.json --output runs/process --seed 17
python -m girac evaluate --config configs/process_example.json --run runs/process --output runs/process_eval
```

The first command fits the process models and source policy. The second freezes the actor and evaluates it under each condition. Choose fresh output directories. The manifests record settings, seeds, data hashes and device. Evaluation writes `metrics.csv` and `trajectories.csv`.

## Bundled example

```bash
python -m girac run --config configs/nns_exact.json --output runs/nns_example --seeds 17 --device cpu
```

This example uses the nonlinear equations across three conditions. [The CPU reference](../reference/nns_exact_summary.csv) uses seeds 17, 117, 217, 317 and 417. For gain pulses on the WC1 process, see the [paper experiments](../experiments/nns/README.md).
