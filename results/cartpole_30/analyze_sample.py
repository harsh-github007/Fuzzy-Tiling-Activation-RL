"""Summarise the short CartPole experiment. Only the Python standard library is needed."""
from argparse import ArgumentParser
import csv
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, median, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = range(200, 230)
CONDITIONS = {
    (1, "none"): "plain_1",
    (1, "tanh"): "tanh_1",
    (.01, "none"): "plain_0.01",
    (.01, "tanh"): "tanh_0.01",
    (.01, "scaled_tanh"): "scaled_0.01",
}
PAIRS = {
    "tanh_vs_plain_1": ("tanh_1", "plain_1"),
    "tanh_vs_plain_0.01": ("tanh_0.01", "plain_0.01"),
    "scaled_vs_plain_0.01": ("scaled_0.01", "plain_0.01"),
    "scaled_vs_tanh_0.01": ("scaled_0.01", "tanh_0.01"),
    "scaled_vs_plain_reference": ("scaled_0.01", "plain_1"),
    "plain_bound_gap": ("plain_0.01", "plain_1"),
    "tanh_bound_gap": ("tanh_0.01", "tanh_1"),
    "scaled_bound_gap": ("scaled_0.01", "tanh_1"),
    "change_in_tanh_gain": ("tanh_vs_plain_0.01", "tanh_vs_plain_1"),
}


def stats(x):
    if len(x) != 30:
        raise ValueError("Expected 30 independent training seeds")
    # Student's t quantile for P(T <= t) = 0.975 and 29 degrees of freedom.
    m = fmean(x)
    h = 2.045229642132703 * stdev(x) / sqrt(len(x))
    return dict(n=len(x), mean=round(m, 4), low95=round(m-h, 4), high95=round(m+h, 4),
                median=round(median(x), 4), sd=round(stdev(x), 4))


def read_runs(raw):
    if len(list(raw.glob("*.json"))) != 150:
        raise ValueError("Expected exactly 150 runs")
    by_seed, inputs, scores = [], [], []
    configs, versions = None, None
    for seed in SEEDS:
        record = dict(seed=seed)
        for (u, mode), key in CONDITIONS.items():
            path = raw / f"CartPole-v1__{mode}__u{u:g}__seed{seed}.json"
            r = json.loads(path.read_text())
            cfg = r["config"].copy()
            if (cfg.pop("seed"), cfg.pop("bound"), cfg.pop("norm")) != (seed, u, mode):
                raise ValueError(f"Unexpected setup in {path}")
            cfg.pop("label")
            if configs is None:
                configs, versions = cfg, r["versions"]
            if (cfg != configs or r["versions"] != versions or cfg["env"] != "CartPole-v1"
                    or cfg["steps"] != 2500 or cfg["eval_every"] != 500 or r["eval_episodes"] != 5):
                raise ValueError(f"Changed protocol in {path}")
            schedule = [[((5*i+j+1) << 32) + seed for j in range(5)] for i in range(5)]
            if r["eval_seeds"] != schedule:
                raise ValueError(f"Unpaired evaluation in {path}")
            curve = []
            for i, episodes in enumerate(r["eval_returns"]):
                if len(episodes) != 5 or any(not 1 <= v <= 500 or int(v) != v for v in episodes):
                    raise ValueError(f"Missing or invalid episode in {path}")
                curve.append([500*(i+1), fmean(episodes)])
            if len(curve) != 5 or curve != r["curve"] or curve[-1][1] != r["final"]:
                raise ValueError(f"Return mismatch in {path}")
            record[key] = curve[-1][1]
            diag = r["diagnostics"]
            if not all(0 <= v <= 1 for v in diag.values()):
                raise ValueError(f"Invalid diagnostics in {path}")
            scores.append(dict(seed=seed, method=mode, bound=u, final=record[key], **diag))
            inputs.append((key, diag["dead_fraction"]))
        for label, (a, b) in PAIRS.items():
            record[label] = round(record[a]-record[b], 1)
        by_seed.append(record)
    methods = []
    for key in CONDITIONS.values():
        methods.append(dict(method=key, **stats([r[key] for r in by_seed]),
                            all_zero_pct=round(100*fmean(x for k,x in inputs if k == key), 3)))
    differences = []
    for label in PAIRS:
        x = [r[label] for r in by_seed]
        differences.append(dict(contrast=label, **stats(x), positive=sum(v>0 for v in x),
                                tied=x.count(0), negative=sum(v<0 for v in x)))
    manifest = dict(config_common=configs, versions=versions, seeds=list(SEEDS),
                    conditions=list(CONDITIONS), episodes_per_checkpoint=5, checkpoint_count=5,
                    endpoint="mean of the five greedy episode returns at 2500 training steps")
    return manifest, {"scores":scores, "paired_seeds":by_seed, "methods":methods, "contrasts":differences}


def write_files(raw, out):
    manifest, tables = read_runs(raw)
    out.mkdir(parents=True,exist_ok=True)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    for name, rows in tables.items():
        with (out/(name+".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in tables["methods"] + tables["contrasts"]:
        print(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=ROOT/"raw")
    parser.add_argument("--out",type=Path,default=ROOT)
    args = parser.parse_args()
    write_files(args.raw,args.out)
