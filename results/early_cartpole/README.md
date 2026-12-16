# Early learning on CartPole

At u = 0.01, adding tanh changed the mean score by -13.04 points relative to plain FTA.
Individual seed differences ranged from -257.7 to +219.7 points.
Scaled tanh changed the mean by -54.52 points, with differences ranging from -238.4 to +98.5.

Five training seeds (100–104) each cover five settings, for 25 runs of 20,000 steps.
Every 2,000 steps, the greedy policy plays five held-out episodes in a separate environment.
Each setting uses the same reset seeds within a training seed. Actions and trajectories can diverge.
The score averages the ten returns at steps 18,000 and 20,000. The maximum is 500.
The archived study uses recent exploratory training returns and a longer budget, so keep its scores separate.

| Bound u | Method | Mean score | All-zero encodings |
| ---: | --- | ---: | ---: |
| 1 | Plain FTA | 255.38 | 6.9% |
| 1 | Tanh | 243.68 | 0.0% |
| 0.01 | Plain FTA | 251.40 | 54.4% |
| 0.01 | Tanh | 238.36 | 50.9% |
| 0.01 | Scaled tanh | 196.88 | 0.0% |

Scaled tanh feeds `u × tanh(z)` into FTA. It coincides with tanh at u = 1.
Scaling aligns the input range with the tiles but leaves the fuzzy activation amplitude dependent on u.
The last column shows the share of scalar inputs whose entire 20-tile vector was zero during the final
evaluation, averaged across seeds. Policies visit different states, so this diagnostic alone cannot
explain differences in return.

## Paired comparisons

| Contrast | Mean change | 95% t interval | Positive seeds | Sign-flip p |
| --- | ---: | ---: | ---: | ---: |
| Tanh minus plain at u = 1 | -11.70 | [-145.94, +122.54] | 2/5 | 1.0000 |
| Tanh minus plain at u = 0.01 | -13.04 | [-260.21, +234.13] | 2/5 | 0.8125 |
| Change in tanh gain (0.01 minus 1) | -1.34 | [-242.67, +239.99] | 2/5 | 0.9375 |
| Scaled tanh minus plain at u = 0.01 | -54.52 | [-230.17, +121.13] | 3/5 | 0.5000 |

To measure how the signed return gap between bounds changes, subtract the tanh gain at u = 1
from the gain at u = 0.01 for each training seed.
A positive change means tanh helped more or hurt less at the narrow bound.
It can also arise if performance falls at u = 1. Check both gains before claiming a benefit.

Intervals use five paired training-seed differences. The exact two-sided sign-flip test assumes
independent differences symmetric about zero under the null. With five pairs its smallest possible
p-value is 0.0625. Comparisons are exploratory, without a correction for multiple tests.
An interval spanning zero leaves the direction uncertain.

## Reproduce

Inspect [individual seed scores](paired_seeds.csv) and [episode-level data](raw/).
To audit the saved runs and regenerate this report and CSV, run from the repository root with Python 3.10+.

```sh
python -m experiments.report_early
```

For a fresh CPU run with PyTorch, NumPy and Gymnasium installed, use the commands below.
The trainer reuses complete matching runs under `runs/early_cartpole/`.

```sh
python -m experiments.early_cartpole
python -m experiments.report_early --raw runs/early_cartpole --out runs/early_cartpole/report
```
