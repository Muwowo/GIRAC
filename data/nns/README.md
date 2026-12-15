# Nonlinear numerical system trajectories

These three synthetic trajectories supply the initial histories and simulator training data for the NNS example.

| File | Condition | Observation gain | Output gain | Input gain | Coupling gain |
| --- | --- | ---: | ---: | ---: | ---: |
| `case1_wc_1.csv` | WC1 | 1.00 | 1.00 | 1.00 | 1.00 |
| `case1_wc_2.csv` | WC2 | 1.15 | 1.10 | 0.85 | 1.25 |
| `case1_wc_3.csv` | WC3 | 1.30 | 1.20 | 0.70 | 1.50 |

Each series is in chronological order. Its columns are `time,u1,u2,o1,o2,o3,y1`, where `u1,u2` are the manipulated inputs, `o1,o2,o3` are the observations, and `y1` is the output. The exact-equation workflow uses these values in their original numerical coordinates.

## Input-gain experiments

The [experiment guide](../../experiments/nns/README.md) lists the commands. Install the policy, simulator and trajectory files with `python -m experiments.fetch nns traces`.

| Path | Contents |
| --- | --- |
| `simulator/wc1.pt` | Observation and output GRU state dictionaries. |
| `transfer/` | Simulator-trained policies, training histories, and the robust critics used for the physical grid. |
| `policies/` | Direct-training actors, per-run settings and `training.csv` with one row per episode. |
| `scores/traces.csv.gz` | Main 200-step trials keyed by cohort, method, run, gain, start and step. |
| `scores/trials.csv` | Pulse, recovery and full-trial scores. |
| `scores/run_means.csv` | Five-start averages by policy and gain. |
| `scores/four_gains.csv` | Means and sample standard deviations over policies. |
| `scores/trajectories.csv.gz` | Frozen feedback and nominal-command replay. This file numbers steps from zero. |
| `scores/windows.csv.gz` | Physical successors and PGD values for 2,500 nominal histories. |
| `scores/CHAIN/`, `scores/AQ-TD3/` | Extended comparisons. |

The `archive` cohort transfers from a simulator. The `matched` cohort trains directly on the nonlinear equations. Tracking MAE uses the fixed target 0.40. Deviation uses the same policy and start under unit gain as its reference. In `trials.csv`, `peak` is the largest absolute deviation from that reference. The supplementary score `peak_abs_error` instead measures the largest absolute tracking error.

Average each policy's scores over starts, then over the four non-unit gains. For worst-gain MAE take the largest start-averaged MAE per policy before averaging over policies.
