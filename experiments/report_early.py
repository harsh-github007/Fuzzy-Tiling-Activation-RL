"""Validate the early CartPole pilot and rebuild its report without training libraries.

Run from the repository root with python -m experiments.report_early.
"""
import argparse
import csv
import json
from math import isclose
from os.path import relpath
from pathlib import Path
from statistics import fmean

from experiments.paired_audit import final, paired, validate_curve

REPORT = Path(__file__).resolve().parents[1] / "results" / "early_cartpole"
SEEDS = range(100, 105)
ARMS = {
    (1, "none"): "plain_reference", (1, "tanh"): "tanh_reference",
    (0.01, "none"): "plain_extreme", (0.01, "tanh"): "tanh_extreme",
    (0.01, "scaled_tanh"): "scaled_extreme",
}
CONTRASTS = {
    "tanh_gain_reference": "Tanh minus plain at u = 1",
    "tanh_gain_extreme": "Tanh minus plain at u = 0.01",
    "change_in_gain": "Change in tanh gain (0.01 minus 1)",
    "scaled_gain_extreme": "Scaled tanh minus plain at u = 0.01",
}


def load(raw):
    """Check the entire five-by-five design, down to evaluation reset seeds."""
    runs = {}
    versions = None
    for path in sorted(raw.glob("*.json")):
        row = json.loads(path.read_text())
        cfg = row["config"]
        seed, u, method = cfg["seed"], cfg["bound"], cfg["norm"]
        key = (seed, u, method)
        if type(seed) is not int or seed not in SEEDS or (u, method) not in ARMS or key in runs:
            raise ValueError(f"Duplicate or unexpected run in {path}.")
        expected = dict(env="CartPole-v1", net="fta", norm=method, bound=u, tiles=20, eta=None,
                        hidden=64, target_network=False, target_update=1000, steps=20_000,
                        lr=1e-4, gamma=0.99, batch=64, buffer=100_000, warmup=1000,
                        epsilon=0.1, eval_every=2000, eval_window=10, seed=seed,
                        label=f"FTA {method} (u={u:g})")
        if versions is None:
            versions = row["versions"]
        if (cfg != expected or row["protocol"] != "fta-paired-greedy-v1"
                or row["versions"] != versions or row["eval_episodes"] != 5):
            raise ValueError(f"Unexpected protocol, configuration or software in {path}.")
        schedule = [[((5 * i + j + 1) << 32) + seed for j in range(5)] for i in range(10)]
        if row["eval_seeds"] != schedule:
            raise ValueError(f"Mismatched held-out reset seeds in {path}.")
        curve = validate_curve(row)
        scores = row["eval_returns"]
        if len(scores) != len(curve) or any(
            len(group) != 5 or not all(1 <= x <= 500 and int(x) == x for x in group)
            or fmean(group) != score for group, score in zip(scores, curve)
        ):
            raise ValueError(f"Inconsistent CartPole episode returns in {path}.")
        if not isclose(final(curve), row["final"], abs_tol=1e-10, rel_tol=0):
            raise ValueError(f"Incorrect endpoint in {path}.")
        dead = row["diagnostics"]["dead_fraction"]
        if not 0 <= dead <= 1:
            raise ValueError(f"Invalid fraction of all-zero encodings in {path}.")
        runs[key] = round(final(curve), 1), dead  # 10 integer returns per endpoint
    if len(runs) != len(SEEDS) * len(ARMS):
        raise ValueError(f"Expected 25 distinct runs in {raw}, found {len(runs)}.")
    return runs


def by_seed(runs):
    rows = []
    for seed in SEEDS:
        s = {name: runs[seed, u, method][0] for (u, method), name in ARMS.items()}
        reference = s["tanh_reference"] - s["plain_reference"]
        extreme = s["tanh_extreme"] - s["plain_extreme"]
        rows.append(dict(seed=seed, **s, tanh_gain_reference=round(reference, 1),
                         tanh_gain_extreme=round(extreme, 1), change_in_gain=round(extreme - reference, 1),
                         scaled_gain_extreme=round(s["scaled_extreme"] - s["plain_extreme"], 1)))
    return rows


def write_report(runs, out, raw_link="raw"):
    rows = by_seed(runs)
    arms, contrasts = [], []
    for u, method in ARMS:
        name = {"none": "Plain FTA", "tanh": "Tanh", "scaled_tanh": "Scaled tanh"}[method]
        scores, dead = zip(*(runs[seed, u, method] for seed in SEEDS))
        arms.append(f"| {u:g} | {name} | {fmean(scores):.2f} | {fmean(dead):.1%} |")
    for key, label in CONTRASTS.items():
        values = [row[key] for row in rows]
        stats = paired(values)
        m, h = stats["effect"], stats["half_width"]
        contrasts.append(f"| {label} | {m:+.2f} | [{m-h:+.2f}, {m+h:+.2f}] | "
                         f"{sum(x > 0 for x in values)}/5 | {stats['p']:.4f} |")
    gains = [row["tanh_gain_extreme"] for row in rows]
    scaled = [row["scaled_gain_extreme"] for row in rows]
    lines = [
        "# Early learning on CartPole",
        "",
        f"At u = 0.01, adding tanh changed the mean score by {fmean(gains):+.2f} points relative to plain FTA.",
        f"Individual seed differences ranged from {min(gains):+.1f} to {max(gains):+.1f} points.",
        f"Scaled tanh changed the mean by {fmean(scaled):+.2f} points, with differences ranging "
        f"from {min(scaled):+.1f} to {max(scaled):+.1f}.",
        "",
        "Five training seeds (100–104) each cover five settings, for 25 runs of 20,000 steps.",
        "Every 2,000 steps, the greedy policy plays five held-out episodes in a separate environment.",
        "Each setting uses the same reset seeds within a training seed. Actions and trajectories can diverge.",
        "The score averages the ten returns at steps 18,000 and 20,000. The maximum is 500.",
        "The archived study uses recent exploratory training returns and a longer budget, so keep its scores separate.",
        "",
        "| Bound u | Method | Mean score | All-zero encodings |",
        "| ---: | --- | ---: | ---: |",
        *arms,
        "",
        "Scaled tanh feeds `u × tanh(z)` into FTA. It coincides with tanh at u = 1.",
        "Scaling aligns the input range with the tiles but leaves the fuzzy activation amplitude dependent on u.",
        "The last column shows the share of scalar inputs whose entire 20-tile vector was zero during the final",
        "evaluation, averaged across seeds. Policies visit different states, so this diagnostic alone cannot",
        "explain differences in return.",
        "",
        "## Paired comparisons",
        "",
        "| Contrast | Mean change | 95% t interval | Positive seeds | Sign-flip p |",
        "| --- | ---: | ---: | ---: | ---: |",
        *contrasts,
        "",
        "To measure how the signed return gap between bounds changes, subtract the tanh gain at u = 1",
        "from the gain at u = 0.01 for each training seed.",
        "A positive change means tanh helped more or hurt less at the narrow bound.",
        "It can also arise if performance falls at u = 1. Check both gains before claiming a benefit.",
        "",
        "Intervals use five paired training-seed differences. The exact two-sided sign-flip test assumes",
        "independent differences symmetric about zero under the null. With five pairs its smallest possible",
        "p-value is 0.0625. Comparisons are exploratory, without a correction for multiple tests.",
        "An interval spanning zero leaves the direction uncertain.",
        "",
        "## Reproduce",
        "",
        f"Inspect [individual seed scores](paired_seeds.csv) and [episode-level data]({raw_link}/).",
        "To audit the saved runs and regenerate this report and CSV, run from the repository root with Python 3.10+.",
        "",
        "```sh",
        "python -m experiments.report_early",
        "```",
        "",
        "For a fresh CPU run with PyTorch, NumPy and Gymnasium installed, use the commands below.",
        "The trainer reuses complete matching runs under `runs/early_cartpole/`.",
        "",
        "```sh",
        "python -m experiments.early_cartpole",
        "python -m experiments.report_early --raw runs/early_cartpole --out runs/early_cartpole/report",
        "```",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired_seeds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=REPORT / "raw")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    write_report(load(args.raw), args.out, Path(relpath(args.raw, args.out)).as_posix())
    print(f"Validated 25 runs and wrote {args.out / 'README.md'}")
