# Data

## Controller scores

[scores.csv](scores.csv) is Supplementary Data S1. Each row identifies a policy by `experiment`, `method`, `run` and `gain`. Read `run` as text. The `selection` column distinguishes return-selected policies from final-episode policies.

| `experiment` | Rows | Evaluation |
| --- | ---: | --- |
| `NNS_transfer` | 220 | Train in a fitted simulator and test on the nonlinear equations |
| `NNS_direct` | 288 | Train and test on the equations |
| `steam_all` | 180 | Evaluate on both conditions and both model families |
| `steam_excluding_training_fit` | 180 | Omit the WC1 cascade used to train the controller |

Select `Table_1`, `Table_3A` or `Table_3B` in `score_group` to reproduce the corresponding comparisons. The `extended` group contains direct training and two additional controllers. Scores are averaged over five starts. Steam scores first average fits within each condition and family, giving the four groups equal weight.

The pulse lasts from sample 51 through 150. `mae`, `rmse` and `peak_abs_error` compare the output with its setpoint. `deviation` compares it with the output under unit gain from the same history. `travel` sums absolute command changes, and `return` sums rewards. `recovery_mae` covers samples 151–200.

## Nonlinear numerical system

The [three synthetic records](nns/README.md) supply initial histories for the process examples. The pulse tests use WC1. [scores/](nns/scores/) contains per-trial measurements, per-run summaries and paired comparisons. The `peak` in its trial files measures the largest departure from nominal output. The supplementary peak measures tracking error.

## Steam generator

[Trial scores](steam/results/runs.csv) and [forecast errors](steam/results/surrogate_accuracy.csv) are included. [Preparation instructions](../experiments/steam/README.md#data) cover the DaISy source record, the two operating conditions and the noise realization. For each condition, the rows in the released drum-level arrays follow the order of the corresponding trial scores.

## Sintering

[records.csv](sintering/records.csv) contains the six channels used for the operating-range analysis, in acquisition order. The first two are trolley speed and ignition flue flow. The four windbox pressures serve as setpoint proxies.

`python -m experiments.sintering.ranges` fits the source ranges on the first 799 samples. It preserves each span and shifts its center to the median of the 100 samples preceding the final 167. A nonzero move is feasible when both endpoints are in range and its magnitude is at most 0.17 of the source span. [Operating ranges](sintering/operating_ranges.csv) reports the counts by channel.
