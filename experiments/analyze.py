"""Summarise raw JSON runs into summary.json, results.md and charts in the same output folder.

Curves are averaged across seeds, with 95% confidence intervals from Student's t distribution, as in the paper.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

if __package__:
    from .paired_audit import index_runs
else:
    from paired_audit import index_runs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
ORDER = ["DQN", "DQN-Large", "DQN-FTA (u=0.01, k=20)", "DQN-FTA (u=1, k=20)", "DQN-FTA (u=20, k=20)", "DQN-FTA (u=100, k=20)",
         "DQN-FTA-tanh (u=0.01, k=20)", "DQN-FTA-tanh (u=1, k=20)", "DQN-FTA-tanh (u=20, k=20)", "DQN-FTA-tanh (u=100, k=20)"]


def load(output=OUT):
    runs = defaultdict(lambda: defaultdict(list))
    raw = output / "raw"
    rows = [json.loads(f.read_text()) for f in sorted(raw.glob("*.json"))]
    if not rows:
        raise ValueError(f"No runs in {raw}. Pass the same --output folder used for training.")
    grids = {}
    for (exp, label), seeds in index_runs(rows).items():
        if not exp.isidentifier():
            raise ValueError(f"Invalid experiment name {exp!r}.")
        cfg = next(iter(seeds.values()))[0]
        if any({**other, "seed": cfg["seed"]} != cfg for other, _ in seeds.values()):
            raise ValueError(f"Mixed training settings for {exp} / {label}. Use separate output folders.")
        grid = (cfg["env"], cfg["steps"], cfg["eval_every"], set(seeds))
        if grids.setdefault(exp, grid) != grid:
            raise ValueError(f"Inconsistent environments, steps or seeds in {exp}. Check the run folder.")
    for r in rows:
        runs[r["experiment"]][r["config"]["label"]].append(r)
    return runs


def summarise(rs):
    steps = [s for s, _ in rs[0]["curve"]]
    m = np.array([[v for _, v in r["curve"]] for r in rs], float)
    n = m.shape[0]
    mean = np.nanmean(m, 0)
    half = stats.t.ppf(0.975, n - 1) * np.nanstd(m, 0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    last = np.nanmean(m[:, -max(1, len(steps) // 5):], 1)       # each seed's average over the last fifth of training
    return {"steps": steps, "mean": mean.round(1).tolist(), "lo": (mean - half).round(1).tolist(), "hi": (mean + half).round(1).tolist(),
            "seeds": n, "final_mean": round(float(last.mean()), 1),
            "final_ci": round(float(stats.t.ppf(0.975, n - 1) * last.std(ddof=1) / np.sqrt(n)), 1) if n > 1 else 0.0,
            "total_steps": rs[0]["config"]["steps"]}


def main(output=OUT):
    runs = load(output)
    summary = {"experiments": {}}
    lines = ["# Results", "", "Each checkpoint records recent training episode returns. "
             "Final return averages each seed's mean over the last fifth of training. "
             "Intervals use Student's t distribution across seeds.", ""]
    for exp, agents in runs.items():
        labels = sorted(agents, key=lambda l: ORDER.index(l) if l in ORDER else 99)
        summ = [dict(label=l, **summarise(agents[l])) for l in labels]
        ylabel = "Training return per episode (max 500)" if exp == "cartpole" else "Training return per episode"
        name = {"cartpole": "CartPole", "lunarlander": "LunarLander"}.get(exp, exp.replace("_", " ").title())
        note = f"{name} ({summ[0]['total_steps']:,} steps, {summ[0]['seeds']} seeds)"
        summary["experiments"][exp] = {"ylabel": ylabel, "note": note, "agents": summ}
        lines += [f"## {note}", "", "| Agent | Final return | 95% interval |", "| --- | ---: | ---: |"]
        for a in sorted(summ, key=lambda a: -a["final_mean"]):
            lines.append(f"| {a['label']} | {a['final_mean']:.1f} | ±{a['final_ci']:.1f} |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for i, a in enumerate(summ):
            ls = "-" if ("tanh" in a["label"] or not a["label"].startswith("DQN-FTA")) else "--"
            ax.plot(a["steps"], a["mean"], ls, label=a["label"], lw=1.8)
            ax.fill_between(a["steps"], a["lo"], a["hi"], alpha=0.12)
        ax.set_xlabel("Training steps"); ax.set_ylabel(ylabel); ax.set_title(note, loc="left", fontsize=10)
        ax.legend(fontsize=7, ncol=2, frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(output / f"{exp}.png", dpi=160); plt.close(fig)
    summary["intro"] = "Curves show recent training returns. Shaded bands show 95% confidence intervals across seeds."
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    (output / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="same results folder used by run.py")
    try:
        main(parser.parse_args().output)
    except ValueError as exc:
        parser.error(str(exc))
