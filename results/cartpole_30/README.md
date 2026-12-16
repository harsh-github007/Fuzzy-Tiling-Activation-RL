# CartPole at 2,500 steps across 30 training seeds

**Scaled tanh helped early learning at a very narrow tiling bound.** With u = 0.01, it scored higher than both plain FTA and ordinary tanh on all 30 matched training seeds. Compared with plain FTA at the reference bound of 1, its estimated advantage was smaller and uncertain.

| Method | Bound u | Mean return | 95% interval | All-zero vectors |
| --- | ---: | ---: | ---: | ---: |
| Plain FTA | 1 | 237.18 | 209.17 to 265.19 | 0.04% |
| tanh | 1 | 242.03 | 206.93 to 277.13 | 0% |
| Plain FTA | 0.01 | 23.53 | 16.90 to 30.16 | 76.16% |
| tanh | 0.01 | 22.63 | 15.90 to 29.37 | 76.43% |
| Scaled tanh | 0.01 | 254.37 | 214.40 to 294.35 | 0% |

The scaled variant applies **u × tanh(z)** before FTA. This places the input inside the tiling range. At u = 1, scaling is identical to ordinary tanh, so only five distinct settings are needed. The fuzzy edge still uses the original amplitude rule. The all-zero rate is the fraction of scalar features whose entire tile vector was zero during the last five evaluation episodes, averaged across seeds. Different policies visit different states, so these rates alone cannot establish a cause.

![Individual scores and paired differences for 30 seeds](cartpole_30.png)

## What the paired comparisons show

Each row subtracts the second method’s score from the first within each training seed. Intervals use Student’s t distribution with 29 degrees of freedom. These are exploratory comparisons without multiplicity correction.

| Comparison | Mean change | Paired 95% interval | Higher / tied / lower |
| --- | ---: | ---: | ---: |
| Scaled tanh vs plain, both at 0.01 | +230.85 | +190.16 to +271.54 | 30 / 0 / 0 |
| Scaled tanh vs tanh, both at 0.01 | +231.74 | +191.66 to +271.82 | 30 / 0 / 0 |
| tanh vs plain, both at 0.01 | −0.89 | −7.67 to +5.89 | 8 / 4 / 18 |
| tanh vs plain, both at 1 | +4.85 | −32.33 to +42.03 | 17 / 0 / 13 |
| Scaled tanh at 0.01 vs plain at 1 | +17.19 | −26.02 to +60.41 | 18 / 0 / 12 |

Ordinary tanh by itself did not show a clear improvement at either bound. Moving from 1 to 0.01 changed plain FTA scores by −213.65 and ordinary tanh scores by −219.40. The paired change in their gap was −5.75, with a 95% interval from −43.09 to +31.60.

## Scope and limits

- This study used 30 fresh seeds (200–229), five settings, 150 runs and 375,000 total training steps. Gymnasium CartPole-v1 gives one point per step up to 500.
- Each run used 1,000 random warm-up steps and 1,500 further steps with learning. Every 500 steps, the policy acted greedily in a separate environment for five episodes. All 3,750 evaluation returns are in the raw files. The endpoint uses only the 750 episodes at step 2,500.
- Each setting was scored once per training seed by averaging its final five episodes. Intervals use 30 training seeds. All five settings shared reset seeds within a training seed. The same seed does not force an identical training trajectory.
- Neither the original smoke test nor the separate five-seed, 20,000-step study was pooled into this analysis. The latter found an imprecise scaled-minus-plain difference of −54.52 points at 0.01 over the last two checkpoints. Differences in seeds, duration and evaluation schedules prevent a direct estimate of how the effect changes over time.
- The longer Colab study will test persistence by measuring the same contrast at 2,500 steps and again over the last four checkpoints through step 50,000. Its data are separate. These results apply only to early learning on CartPole.

## Files and reproduction

[Per-seed scores and paired differences](paired_seeds.csv) · [Agent means](methods.csv) · [All paired contrasts](contrasts.csv) · [Run diagnostics](scores.csv) · [Training settings](manifest.json) · [Raw data](raw/)

Run these commands in this folder with Python 3.10 or later. The first two use only the standard library.

```sh
python validate_sample.py
python analyze_sample.py --out runs/recomputed
python -m pip install scipy matplotlib
python make_chart.py --raw raw --out runs/recomputed/figure.png
```

For fresh training, the source folder in the standalone bundle or the main project's trainer supplies the FTA layer and evaluator. Training versions are recorded in the manifest. Scores can differ across platforms even with the same seeds.

```sh
python -m pip install torch "gymnasium==1.3.0" numpy
python run_sample.py --out runs/new/raw
python validate_sample.py runs/new/raw
python analyze_sample.py --raw runs/new/raw --out runs/new
```

In the extended Colab notebook, choose **expanded_short** to repeat the 30-seed test above. Its default **extended** preset runs 50,000 steps per agent. Six optional batches let you resume on another day. With Drive persistence enabled, select **aggregate_only** after all six batches to verify and combine all 150 results without more training.
