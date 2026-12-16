# Fuzzy Tiling Activation in Reinforcement Learning

Harsh Raj and Dilshad Shaik investigated how the tiling range affects a deep Q-network (DQN). This project includes their [ETTIS 2024 paper](https://link.springer.com/chapter/10.1007/978-981-97-5703-9_10), [preprint](paper/preprint.pdf), an [interactive explainer](https://harsh-github007.github.io/Fuzzy-Tiling-Activation-RL/), and four sets of follow-up experiments.

## CartPole follow-up with 100 paired seeds

**Does ordinary tanh make the tiling bound matter less?** For each seed, we measured the gap between the highest and lowest final scores across three bounds. The average gap fell from 205.22 points with plain FTA to 169.90 with tanh. The estimated reduction was **35.31 points**. Its paired 95% confidence interval spans −9.94 to +80.56, leaving the direction uncertain.

| Tiling bound | Plain FTA | tanh + FTA | Scaled tanh + FTA |
| --- | ---: | ---: | ---: |
| 0.01 | 305.19 | 358.03 | **473.20** |
| 1 | 471.88 | **484.35** | **484.35** |
| 100 | **490.94** | 446.93 | 457.78 |

**Exploratory finding.** At the narrowest bound, scaling tanh by the bound added 168.01 points over plain FTA (paired 95% interval +131.91 to +204.11) and 115.17 over ordinary tanh (+82.85 to +147.49). At the widest bound, plain FTA scored highest. These additional comparisons have no adjustment for multiple testing. The paper studied ordinary tanh. Scaled tanh is an extension.

Each cell is the average CartPole-v1 return out of 500 across 100 matched training seeds (10000–10099). Each frozen policy played 25 fresh episodes without exploration after 300,000 training steps. The two tanh variants coincide at a bound of 1, so the study trained eight distinct policies per seed. This JAX study uses 20 tiles, no target network and a separate evaluation protocol from the paper and the shorter PyTorch studies.

[View the figure](results/cartpole_100/paired_results.png) · [Paired scores](results/cartpole_100/paired_seeds.csv) · [All comparisons](results/cartpole_100/contrasts.csv) · [Raw data, plan and source (ZIP)](results/cartpole_100/FTA-Bounds-tpu-100of100-complete.zip)

Run `python -IB results/cartpole_100/verify.py` with NumPy and SciPy to recompute the tables from the archived arrays. To repeat training, [open the standalone notebook in Colab](https://colab.research.google.com/github/harsh-github007/Fuzzy-Tiling-Activation-RL/blob/main/notebooks/FTA-Bounds-Study.ipynb), select a v5e-1 TPU and keep the default 100 seeds. Save the ZIP after each batch. Drive is off by default.

### Next check on LunarLander

The [LunarLander CPU notebook](https://colab.research.google.com/github/harsh-github007/Fuzzy-Tiling-Activation-RL/blob/main/notebooks/LunarLander-CPU.ipynb) opens in benchmark mode. It times all eight settings at 2,500 steps with one separate seed and 25 test episodes each. Use this to estimate runtime on your machine. The optional study uses fresh seeds and 300,000 steps per policy. No full LunarLander comparison of scaled tanh is reported here.

## Run the paired experiment in Colab

Download [paired_eval.ipynb](notebooks/paired_eval.ipynb). In [Google Colab](https://colab.research.google.com/), select **File → Upload notebook**. Use a CPU runtime. Choose a preset in the first form, then select **Runtime → Run all**. The notebook embeds its trainer and starts with an empty result folder.

| Preset | Runs | Steps per run | Purpose |
| --- | ---: | ---: | --- |
| `smoke` | 4 | 2,500 | Verify installation, training and export on one seed |
| `early_cartpole` | 25 | 20,000 | Repeat the included five-seed CartPole experiment with scaled tanh |
| `pilot` | 20 by default | 50,000 | Compare plain FTA and tanh at two bounds over five seeds |
| `custom` | configurable | configurable | Add seeds, increase the budget or switch tasks |

For a follow-up, try `pilot` with **ADD_SCALED_TANH** enabled, **EXTREME** set to 0.01 and **FIRST_SEED** set to 100. This uses the same training seed numbers and five settings as the early study. It requires 1.25 million training steps plus evaluation. The evaluation schedule also changes, so interpret it as a longer experiment. For an independent comparison use new seed numbers.

The final ZIP includes episode returns, the exact source snapshot, a settings manifest, tables and a plot. Enable **SAVE_TO_DRIVE** for persistence across Colab sessions. Otherwise save the ZIP before the runtime closes. Each compatible completed run can be reused. An interrupted run restarts from step zero. Library versions and hardware can affect the trajectories.

## What is FTA?

A neural network update can help on one input and hurt on another. Sparse features can reduce overlap in the weights used by different inputs. [Pan, Banman and White](https://arxiv.org/abs/1911.08068) introduced fuzzy tiling activation (FTA) to create sparse features directly.

FTA divides [−u, u] into k tiles of width δ = 2u/k. Each scalar becomes a vector of k outputs. For distance d to a tile, the [implemented rule](fta/layers.py) returns 1 − d when d ≤ η and 0 otherwise. Here η defaults to δ. A fuzzy edge can still respond just outside the nominal bound. For η > 1 an output can be negative. The explainer counts all nonzero responses.

A wide bound can concentrate inputs in a few tiles. A narrow bound can make the whole vector zero. Ordinary tanh maps inputs to [−1, 1]. The exploratory scaled variant uses u × tanh(z) to fit [−u, u]. It leaves the amplitude rule unchanged.

## The paper and earlier experiments

### Published study

The paper reports that plain FTA performed best near u = 1 on LunarLander and u = 100 on CartPole. Among tanh, Batch Norm and Range Norm, tanh performed well across the three tested normalisation bounds on LunarLander. The paper also reports that tanh brought the CartPole learning curves closer together.

![Normalisation methods before FTA on LunarLander](paper/figures/normalizing.png)

[All six figures](paper/figures/) come from the paper. The [reconstruction](experiments/configs.py) sets a uniform budget of 500,000 steps in paper mode and uses 10 seeds per configuration, or 50 for the distribution study. The original CartPole plot ends at 300,000 steps. Labels in the bound sweep figure differ from its caption on the lowest bound and tile count. The reconstruction follows the caption. Other unspecified settings are assumptions.

### Archived shorter runs

[57 archived runs](results/raw/) report **exploratory training returns**. CartPole uses five seeds and 50,000 training steps. LunarLander uses three seeds and 100,000 steps. Each checkpoint averages up to ten recent training episodes. The endpoint averages the final four checkpoints within a seed. Values below are seed means ± the half-width of a 95% t interval.

| Agent | CartPole | LunarLander |
| --- | ---: | ---: |
| FTA at u = 1 | 450.8 ± 63.1 | 50.2 ± 230.7 |
| tanh + FTA at u = 1 | 453.2 ± 38.8 | −6.6 ± 101.0 |
| FTA at u = 100 | 439.5 ± 91.0 | −122.3 ± 153.9 |
| tanh + FTA at u = 100 | 337.3 ± 137.8 | −132.1 ± 124.4 |
| FTA at u = 0.01 | 296.3 ± 90.6 | −167.4 ± 136.2 |
| tanh + FTA at u = 0.01 | 242.4 ± 81.4 | −169.3 ± 45.5 |

Both methods had their highest mean at u = 1 on each task. The shorter runs did not reproduce a clear tanh benefit at extreme bounds. [All six paired intervals](results/paired.json) include zero. See the [full table including ReLU baselines](results/results.md), [CartPole curves](results/cartpole.png) and [LunarLander curves](results/lunarlander.png).

The [audit](experiments/paired_audit.py) checks the curves and intervals against the raw JSON. It subtracts the plain score from the tanh score for each matching seed number. At u = 1 on CartPole the mean difference is +2.375. Omitting one seed at a time gives means from −12.425 to +22.881. The exact two-sided sign-flip diagnostic assumes independent, sign-symmetric differences under the null. Its smallest possible p-value is 0.0625 for five pairs and 0.25 for three. These small samples cannot establish equivalence.

### Early CartPole pilot

The [25 new runs](results/early_cartpole/README.md) report **greedy policy returns on separate episodes**. Each of five seeds (100–104) covers five settings. The same evaluation reset seeds are used across settings. The policy acts without random exploration and its evaluation transitions never enter replay. Score each run using five evaluation episodes at 18,000 steps and five at 20,000 steps.

At u = 0.01, the mean share of scalar inputs that activated no tile was 54.4% for plain FTA, 50.9% for tanh and 0% for scaled tanh in the final evaluation. The scaled variant averaged 54.52 points below plain FTA. The paired 95% interval spans −230.17 to +121.13. This leaves the sign of the effect uncertain. Policies may visit different states, so the all-zero rate alone cannot explain return differences.

![Greedy CartPole learning curves and paired seed differences](results/early_cartpole/paired_results.png)

[Seed-level scores](results/early_cartpole/paired_seeds.csv) · [Raw episodes and configurations](results/early_cartpole/raw/)

### Larger short-run study

The [30-seed experiment](results/cartpole_30/README.md) used seeds 200–229, five model settings and five held-out episodes per checkpoint. After 2,500 steps at u = 0.01, scaled tanh scored 254.37 on average, compared with 23.53 for plain FTA and 22.63 for ordinary tanh. The scaled version improved on plain FTA at the narrow bound in all 30 pairs. Relative to plain FTA at u = 1, the paired interval includes zero. This is evidence about early learning only.

[View the scores and paired intervals](results/cartpole_30/cartpole_30.png) or [download the detailed CSV](results/cartpole_30/paired_seeds.csv).

Upload [extended_cartpole.ipynb](notebooks/extended_cartpole.ipynb) to Colab. Its **expanded_short** preset reproduces this design. The default **extended** study tests the same five settings through 50,000 steps per run. It includes a paired comparison of early and late performance. It can take several hours. The notebook requests Drive access for persistence by default. Turn off SAVE_TO_DRIVE for runtime-only storage or run in batches with Drive enabled. Rebuild with `python notebooks/build_extended_notebook.py`.

## Reproduce locally

Use Python 3.10 or newer from the repository root. The first checks require only the standard library.

```sh
python -IB tests/test_paired_audit.py
python -IB experiments/paired_audit.py --json results/paired.json
python -m experiments.report_early
```

To run training or the full test suite, install the packages in a virtual environment. Node.js 22 or newer runs the JavaScript tests without installing any dependencies.

```sh
python -m pip install torch "gymnasium[box2d]==1.3.0" scipy matplotlib pytest
python -m pytest tests
npm test
python -m experiments.early_cartpole
python -m experiments.report_early --raw runs/early_cartpole --out runs/early_cartpole/report
```

For the original training-return experiments, choose a new output path for fresh training. Reuse the same folder to resume a compatible experiment. The quick command with no output path checks the archived data and will normally train zero agents. The [archive notebook](notebooks/run_experiments.ipynb) defaults to viewing saved results. To train from that notebook, open it in this checkout so it finds the updated scripts.

```sh
python experiments/run.py quick --output runs/quick
python experiments/analyze.py --output runs/quick
python experiments/run.py paper cartpole --output runs/paper-cartpole
python experiments/analyze.py --output runs/paper-cartpole
```

The [DQN](fta/agent.py) uses two 64-unit hidden layers and a linear action head. DQN-Large widens the last hidden layer to 64 × k. Defaults include Adam at 0.0001, a replay buffer of 100,000, batch size 64, γ = 0.99 and ε = 0.1 during training. The optional target network updates every 1,000 steps. The paired study uses 20 tiles and no target network.

After changing the layer, trainer or evaluator, regenerate the standalone notebook with `python notebooks/build_paired_notebook.py`. To preview the site over HTTP, run `python -m http.server 8000 --bind 127.0.0.1` and visit [the local explainer](http://127.0.0.1:8000/). The static site uses relative paths and needs no build step.
