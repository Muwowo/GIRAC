# Steam generator

The controller adjusts fuel and air to track drum level. The load and inner-loop reference follow their recorded trajectories. A gain pulse scales changes from the initial fuel and air settings over samples 51–150 of each 200-sample trial.

## Replay

From the repository root, install the experiment dependencies and fetch the fitted models, actors and reference traces.

```bash
python -m pip install -c constraints.txt -e '.[experiments]'
python -m experiments.fetch steam traces
python -m experiments.steam.prepare
python -m experiments.steam.forecast --check
python -m experiments.steam.evaluate --extended --check
python -m experiments.steam.paired --check
```

The three checks cover the forecast scores, 9,000 control trials and 2,000 paired trials. Omit `--extended` to run only the seven controllers in Table 3. Each run writes to `runs/steam/results/`. The reference files stay in `data/steam/results/`.

| Output | Contents |
| --- | --- |
| `surrogate_accuracy.csv`, `surrogate_long_rollouts.csv` | One-step and recursive forecast errors for Table 2 and Figure 10 |
| `runs.csv`, `wc*_outputs.npz` | Scores and drum levels for the seven controllers. The rows of `level` follow the trial order within each condition. |
| `pooled.csv`, `independent_fits.csv` | Pooled scores and gain-specific MAEs after excluding the training cascade |
| `CHAIN/`, `AQ-TD3/` | Additional controllers in the supplementary scores |
| `paired_training/` | Seed-level comparisons of scheduled and zero perturbation radii for Table B.1 |

The four non-unit gains are 0.70, 0.85, 1.15 and 1.30. Each trial has a unit-gain reference at the same start. Average over starts and model fits within each condition and model family, then give the four condition–family groups equal weight. The reference pooled GIRAC MAE is 0.0852 with all models and 0.0873 with the training cascade excluded.

## Data

`prepare` checks the SHA-256 digest of the [DaISy steam generator record](https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/steamgen.dat.gz) and creates both 4,800-sample conditions. To use a local copy, pass `steamgen.dat.gz` or `steamgen.dat` as its argument.

WC1 takes the first half of the record. WC2 multiplies the four inputs of the second half by 1.20. The exact noise added to the three observations and drum level is in `data/steam/wc2_noise.csv.gz`. Its Gaussian standard deviation was set to 10% of each channel's sample standard deviation. Both conditions use the first 2,880 WC1 rows for scaling. Each has 2,880 fitting, 720 validation and 1,200 test samples.

The original record is from B. De Moor (ed.), [DaISy, Database for the Identification of Systems](https://homes.esat.kuleuven.be/~tokka/daisydata.html), KU Leuven, Process Industry Systems, dataset 98-003, Abbott Power Plant steam generator model. Please cite the dataset when using it.

## Refit

```bash
python -m experiments.steam.models
python -m experiments.steam.forecast --models runs/steam/models
python -m experiments.shared.train_matched --case steam --mode GIRAC --seed 17 \
    --device cpu --models runs/steam/models
```

The first command fits three GRU cascades and one damped linear predictor per condition. The last command trains one controller on the WC1 cascade fitted with seed 17. To retrain and evaluate the full Table 3 cohort, run the following after model fitting.

```bash
for method in GIRAC DDPG TD3 SWTD3 VI-TD3 PPO A2C; do
    for seed in 17 117 217 317 417; do
        python -m experiments.shared.train_matched --case steam --mode "$method" \
            --seed "$seed" --device cpu --models runs/steam/models
    done
done
python -m experiments.steam.evaluate --models runs/steam/models --policies runs/steam/policies
```

For the paired experiment, both branches reuse the networks, optimizers, replay buffer and random states after episode 75. Only the radius changes during the last 25 episodes.

```bash
for seed in 17 117 217 317 417; do
    python -m experiments.steam.paired --seed "$seed" --models runs/steam/models
done
python -m experiments.steam.paired --models runs/steam/models \
    --policies runs/steam/results/paired_training
```

Use the released checkpoints for direct comparisons with the tables. Refitting can produce different policies across PyTorch versions and CPU backends.
