"""Audit the reduced experiment and compare tanh to plain FTA by seed.

Only the checked-in JSON files are read. This module has no training dependencies.
"""
from collections import defaultdict
from itertools import product
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
# Student's t quantile at .975, indexed by the number of independent seeds.
T975 = {3: 4.302652729696142, 5: 2.7764451051977987}


def paired(differences):
    """Two-sided sign-flip diagnostic, conditional on the absolute differences."""
    n = len(differences)
    if n not in T975 or not all(isfinite(x) for x in differences):
        raise ValueError("The saved experiment uses three or five finite contrasts.")
    observed = abs(fsum(differences))
    extreme = 0
    for signs in product((-1, 1), repeat=n):
        value = abs(fsum(s * v for s, v in zip(signs, differences)))
        extreme += value >= observed or isclose(value, observed, abs_tol=1e-12)
    loo = [mean(differences[:i] + differences[i+1:]) for i in range(n)]
    return {"seeds": n, "effect": mean(differences), "half_width": T975[n] * stdev(differences) / sqrt(n),
            "p": extreme / 2**n, "loo_min": min(loo), "loo_max": max(loo)}


def validate_curve(row):
    cfg, curve = row["config"], row["curve"]
    step, end = cfg["eval_every"], cfg["steps"]
    if not (type(step) is int and type(end) is int and 0 < step <= end and end % step == 0):
        raise ValueError("Invalid step budget.")
    if [x for x, _ in curve] != list(range(step, end + 1, step)):
        raise ValueError("Missing, shifted or duplicate checkpoint.")
    if any(type(x) not in (float, int) or not isfinite(x) for _, x in curve):
        raise ValueError("Non-finite return.")
    return [x for _, x in curve]


def index_runs(rows):
    index = defaultdict(dict)
    for r in rows:
        cfg = r["config"]
        key = (r["experiment"], cfg["label"])
        seed = cfg["seed"]
        if type(seed) is not int or seed in index[key]:
            raise ValueError(f"Invalid or duplicate seed for {key}.")
        index[key][seed] = (cfg, validate_curve(r))
    return index


def final(values):
    return mean(values[-max(1, len(values) // 5):])


def check_summary(index, summary):
    """Check each plotted point and interval against the raw seed returns."""
    pending = set(index)
    for env, experiment in summary["experiments"].items():
        for chart in experiment["agents"]:
            key = env, chart["label"]
            if key not in pending:
                raise ValueError(f"Missing or repeated chart for {key}.")
            pending.remove(key)
            runs = index[key]
            n = len(runs)
            if n not in T975 or n != chart["seeds"] or set(runs) != set(range(n)):
                raise ValueError(f"Incorrect seed coverage for {key}.")
            cfg = runs[0][0]
            if any({**c, "seed": 0} != cfg for c, _ in runs.values()):
                raise ValueError(f"Configuration changed between seeds for {key}.")
            steps = list(range(cfg["eval_every"], cfg["steps"] + 1, cfg["eval_every"]))
            if chart["steps"] != steps or chart["total_steps"] != cfg["steps"]:
                raise ValueError(f"Incorrect training grid for {key}.")

            def compare(saved, raw):
                if not isclose(saved, raw, rel_tol=0, abs_tol=.0500001):
                    raise ValueError(f"Rounded value does not match the raw runs for {key}.")

            curves = [v for _, v in runs.values()]
            for field in ("mean", "lo", "hi"):
                if len(chart[field]) != len(steps):
                    raise ValueError(f"Incomplete series for {key}.")
            for i, values in enumerate(zip(*curves)):
                midpoint = mean(values)
                half = T975[n] * stdev(values) / sqrt(n)
                for field, value in [("mean", midpoint), ("lo", midpoint-half), ("hi", midpoint+half)]:
                    compare(chart[field][i], value)
            endpoints = [final(v) for v in curves]
            compare(chart["final_mean"], mean(endpoints))
            compare(chart["final_ci"], T975[n] * stdev(endpoints) / sqrt(n))
    if pending:
        raise ValueError("The summary omits saved runs.")


def compare_pairs(index):
    contrasts = []
    for (env, label), runs in sorted(index.items()):
        cfg = runs[0][0]
        if cfg["net"] != "fta" or cfg["norm"] != "tanh":
            continue
        plain = index.get((env, label.replace("FTA-tanh", "FTA")))
        if not plain or plain.keys() != runs.keys():
            raise ValueError(f"Unpaired seeds for {env} {label}.")
        diffs = []
        for seed, (config, values) in sorted(runs.items()):
            base, control = plain[seed]
            if base != {**config, "norm": "none", "label": label.replace("FTA-tanh", "FTA")}:
                raise ValueError(f"Different settings in pair for {env} {label}.")
            diffs.append(final(values) - final(control))
        contrasts.append({"environment": env, "u": cfg["bound"], **paired(diffs)})
    return contrasts


def audit():
    index = index_runs(json.loads(f.read_text()) for f in sorted((RESULTS / "raw").glob("*.json")))
    check_summary(index, json.loads((RESULTS / "summary.json").read_text()))
    return compare_pairs(index)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write the website's paired comparisons")
    args = parser.parse_args()
    rows = audit()
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("Environment     u       n  tanh - plain    95% half-width    flip p      leave-one-out range")
    for row in rows:
        print("{environment:<13} {u:>6g} {seeds:>3} {effect:+12.3f} {half_width:17.2f}"
              " {p:9.4f}     [{loo_min:+.3f}, {loo_max:+.3f}]".format(**row))
