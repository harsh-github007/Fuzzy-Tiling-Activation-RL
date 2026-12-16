"""Audit the 30-seed, 2,500-step CartPole study using only the standard library.

    python validate_sample.py raw
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

SEEDS = range(200, 230)
ARMS = {"plain_1": (1., "none"), "tanh_1": (1., "tanh"), "plain_0.01": (.01, "none"),
        "tanh_0.01": (.01, "tanh"), "scaled_0.01": (.01, "scaled_tanh")}
T975_DF29 = 2.045229642132703
STEPS = [500, 1000, 1500, 2000, 2500]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(row, seed, bound, method, versions):
    cfg = dict(env="CartPole-v1", net="fta", norm=method, bound=bound, tiles=20,
               eta=None, hidden=64, target_network=False, target_update=1000, steps=2500,
               lr=1e-4, gamma=.99, batch=64, buffer=100000, warmup=1000, epsilon=.1,
               eval_every=500, eval_window=10, seed=seed, label=f"FTA {method} (u={bound:g})")
    check(row["config"] == cfg and row["protocol"] == "fta-paired-greedy-v1", "wrong configuration")
    check(row["versions"] == versions and row["eval_episodes"] == 5, "inconsistent software or budget")
    resets = row["eval_seeds"]
    check([len(g) for g in resets] == [5]*5 and
          [s for g in resets for s in g] == [seed + j * 2**32 for j in range(1, 26)],
          "wrong episode seeds")
    groups = row["eval_returns"]
    check([len(g) for g in groups] == [5]*5 and
          all(type(r) in (int, float) and 1 <= r <= 500 and int(r) == r for g in groups for r in g),
          "invalid episode count or return")
    check(row["curve"] == [[t, mean(g)] for t, g in zip(STEPS, groups)]
          and row["final"] == mean(groups[-1]), "inconsistent greedy scores")
    check([step for step, score in row["train_curve"] if 1 <= score <= 500] == STEPS,
          "bad training checkpoints")
    # CartPole gives one point per step, with 64 scalar encodings on each step.
    d = row["diagnostics"]
    dead, nonzero = d["dead_fraction"], d["nonzero_fraction"]
    total = 64 * sum(groups[-1])
    check(0 <= dead <= 1 and 0 <= nonzero <= 1 - dead and d["negative_fraction"] == 0,
          "impossible tile statistics")
    for count in (dead * total, nonzero * total * 20):
        check(abs(count - round(count)) < 1e-7, "tile count inconsistent with final episodes")
    # Integer totals retain exact ties. Only the final five-episode group enters each score.
    return int(sum(groups[-1])), dead


def summarize(totals):
    check(len(totals) == 30, "expected one observation per training seed")
    m = mean(totals) / 5
    h = T975_DF29 * stdev(totals) / (5 * math.sqrt(30))
    return dict(n=30, mean=m, lower95=m-h, upper95=m+h)


def audit(raw):
    files = {f"CartPole-v1__{method}__u{u:g}__seed{seed}.json": (seed, name, u, method)
             for seed in SEEDS for name, (u, method) in ARMS.items()}
    check({path.name for path in raw.glob("*.json")} == set(files), "expected exactly 150 specified runs")
    scores, warmup, versions = {}, {}, None
    for fn, (seed, name, u, method) in files.items():
        try:
            row = json.loads((raw / fn).read_text())
            if versions is None:
                versions = row["versions"]
                check(set(versions) == {"torch", "gymnasium", "numpy"}, "missing software versions")
            scores[seed, name] = validate(row, seed, u, method, versions)
            check(warmup.setdefault(seed, row["train_curve"][:2]) == row["train_curve"][:2],
                  "training data differ during fully random warmup")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{fn} failed validation ({exc})") from exc
    arms = {}
    for name in ARMS:
        values, dead = zip(*(scores[s, name] for s in SEEDS))
        arms[name] = dict(**summarize(values), mean_dead_fraction=mean(dead))
    paired = {}
    for seed in SEEDS:
        p, t, q, v, w = [scores[seed, name][0] for name in ARMS]
        contrasts = dict(tanh_gain_reference=t-p, tanh_gain_extreme=v-q,
                         change_in_gain=(v-q)-(t-p), scaled_gain_extreme=w-q)
        for key, value in contrasts.items():
            paired.setdefault(key, []).append(value)
    effects = {key: dict(**summarize(x), positive=sum(i > 0 for i in x), tied=x.count(0),
                         negative=sum(i < 0 for i in x)) for key, x in paired.items()}
    return dict(versions=versions, runs=len(scores), endpoint_step=2500, paired_seeds=30,
                arms=arms, contrasts=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?", default=Path(__file__).resolve().parent / "raw")
    print(json.dumps(audit(parser.parse_args().raw), indent=2, allow_nan=False))
