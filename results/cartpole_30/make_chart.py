"""Plot the 30-seed CartPole study. Requires Python 3.10+, Matplotlib and SciPy.

    python make_chart.py --raw raw --out cartpole_30.png
"""
import argparse
import json
from math import ceil, floor, hypot, sqrt
from pathlib import Path
from statistics import fmean, stdev

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import t

SEEDS = range(200, 230)
ARMS = [(1, "none"), (1, "tanh"), (0.01, "none"), (0.01, "tanh"), (0.01, "scaled_tanh")]
METHODS = {"none": "Plain FTA", "tanh": "tanh + FTA", "scaled_tanh": "Scaled tanh + FTA"}
CONTRASTS = [(1, 0, "tanh − plain"), (3, 2, "tanh − plain"),
             (4, 2, "Scaled tanh − plain"), (4, 3, "Scaled tanh − tanh")]


def load(raw):
    """Verify every training seed, setting, evaluation seed and return before plotting."""
    records, shared = {}, None
    for path in sorted(raw.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        cfg = row["config"]
        arm, seed = (cfg["bound"], cfg["norm"]), cfg["seed"]
        key = arm, seed
        if type(seed) is not int or seed not in SEEDS or arm not in ARMS or key in records:
            raise ValueError(f"Unexpected or repeated run in {path}")
        fixed = {k: v for k, v in cfg.items() if k not in {"bound", "norm", "seed", "label"}}
        if shared is None:
            shared = fixed, row["versions"]
        if shared != (fixed, row["versions"]) or row["protocol"] != "fta-paired-greedy-v1":
            raise ValueError(f"Mixed training configurations or software in {path}")
        if (cfg["env"], cfg["steps"], cfg["eval_every"], cfg["tiles"], cfg["net"],
                row["eval_episodes"]) != ("CartPole-v1", 2500, 500, 20, "fta", 5):
            raise ValueError(f"Unexpected study configuration in {path}")
        expected = [[((5 * i + j + 1) << 32) + seed for j in range(5)] for i in range(5)]
        groups = row["eval_returns"]
        if (row["eval_seeds"] != expected or len(groups) != 5 or any(
                len(g) != 5 or any(not (1 <= x <= 500 and int(x) == x) for x in g)
                for g in groups)):
            raise ValueError(f"Invalid evaluation episodes or reset seeds in {path}")
        curve = [[500 * i, fmean(g)] for i, g in enumerate(groups, 1)]
        if row["curve"] != curve or row["final"] != curve[-1][1]:
            raise ValueError(f"Invalid curve or final score in {path}")
        records[key] = curve[-1][1]
    if len(records) != len(SEEDS) * len(ARMS):
        raise ValueError(f"Expected 150 unique runs. Found {len(records)}.")
    scores = [[records[arm, seed] for seed in SEEDS] for arm in ARMS]
    levels = [(u, METHODS[method], values) for (u, method), values in zip(ARMS, scores)]
    changes = [(ARMS[a][0], label, [v - w for v, w in zip(scores[a], scores[b])])
               for a, b, label in CONTRASTS]
    return levels, changes


def interval(values):
    n = len(values)
    mean = fmean(values)
    half = t.ppf(.975, n - 1) * stdev(values) / sqrt(n)
    return mean, mean - half, mean + half


def swarm(xs, distance):
    """Stack overlapping points vertically only, preserving each horizontal value."""
    points = []
    for x in sorted(xs):
        nearby = [(a, b) for a, b in points if x - a < distance]
        candidates = [0.]
        for a, b in nearby:
            dy = sqrt(max(0, distance ** 2 - (x - a) ** 2))
            candidates.extend((b - dy, b + dy))
        y = min((y for y in candidates if all(hypot(x - a, y - b) > distance - 1e-7
                                               for a, b in nearby)), key=abs)
        points.append((x, y))
    low, high = min(y for _, y in points), max(y for _, y in points)
    return [(x, y - (high + low) / 2) for x, y in points], high - low


def figure(levels, changes):
    ink, muted, seed, grid = "#191a1f", "#51545e", "#696f7a", "#e1e3e6"
    accent, paper = "#c6420a", "#fcfcfb"
    W, left, right = 1220, 312, 916
    mean_col, ci_col = 1000, 1176
    panels = []
    for delta, rows in [(False, levels), (True, changes)]:
        low = min(min(v) for _, _, v in rows)
        high = max(max(v) for _, _, v in rows)
        lo = min(-100, 100 * floor(low / 100)) if delta else 0
        hi = max(100, 100 * ceil(high / 100)) if delta else 500

        def xloc(value):
            return left + (right - left) * (value - lo) / (hi - lo)

        ticks = [(tick, xloc(tick)) for tick in range(lo, hi + 1, 100)]
        plotted = []
        for u, label, values in rows:
            stats = interval(values)
            dots, height = swarm([xloc(v) for v in values], 5.8)
            plotted.append((u, label, stats, list(map(xloc, stats)), dots, height))
        panels.append((delta, ticks, plotted))

    # Reserve enough space for the most concentrated strip in each row.
    heights = [[max(60, ceil(r[-1]) + 36) for r in rows] for _, _, rows in panels]
    H = 136 + sum(80 + sum(h) + 24 for h in heights) + 72
    fig = Figure(figsize=(W / 72, H / 72), dpi=144, facecolor=paper)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()

    def text(x, y, s, size=14, color=ink, weight="normal", align="left", mono=False):
        ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
                fontweight=weight, family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    def line(x1, y1, x2, y2, color=grid, width=.85):
        ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="round")

    def marker(m, l, h, y):
        line(l, y, h, y, accent, 2.6)
        for x in [l, h]:
            line(x, y - 3.5, x, y + 3.5, accent, 1.7)
        ax.scatter([m], [y], marker="D", s=44, c=accent, linewidths=.7, edgecolors=paper, zorder=4)

    text(42, 43, "CartPole after 2,500 training steps", 30, weight="bold")
    text(44, 81, "30 matched seeds across 150 runs. Each score averages five held-out episodes with a greedy policy.", 15, muted)
    ax.scatter([48], [112], c=seed, s=24, linewidths=0)
    text(61, 112, "One seed", 13, muted)
    marker(189, 168, 210, 112)
    text(221, 112, "Mean and 95% confidence interval", 13, muted)
    y = 136
    for (delta, ticks, rows), sizes in zip(panels, heights):
        line(44, y, ci_col, y, "#c9cbce", 1)
        title = "Paired differences" if delta else "Final return"
        guide = ("Positive values favor the first method in each pair." if delta
                 else "Higher scores mean the pole stayed upright longer.")
        text(44, y + 26, title, 19, weight="bold")
        text(left, y + 26, guide, 14, muted)
        for x, s, align in [(44, "Bound", "left"), (132, "Comparison" if delta else "Method", "left"),
                             (mean_col, "Mean", "right"), (ci_col, "95% interval", "right")]:
            text(x, y + 60, s, 12.5, muted, "bold", align)
        y += 80
        end = y + sum(sizes)
        for value, x in ticks:
            zero = delta and value == 0
            label = (f"{value:+d}" if delta and value else str(value)).replace("-", "−")
            text(x, y - 20, label, 12, ink if zero else muted, "bold" if zero else "normal", "center")
            line(x, y, x, end, "#868993" if zero else grid, 1.45 if zero else .8)
        for i, ((u, label, stats, positions, dots, span), size) in enumerate(zip(rows, sizes)):
            center = y + size / 2
            if i and rows[i - 1][0] != u:
                line(44, y, ci_col, y)
            text(44, center, f"u = {u:g}", 13, muted)
            text(132, center, label, 14.5)
            # Separate the confidence interval from the dots so even ties remain visible.
            ax.scatter([x for x, _ in dots], [center - 8 + v for _, v in dots], s=23.5,
                       color=seed, lw=0, zorder=3)
            marker(*positions, center + max(9, span / 2 + 4))

            def fmt(v):
                return (f"{v:+.1f}" if delta else f"{v:.1f}").replace("-", "−")

            m, l, h = map(fmt, stats)
            text(mean_col, center, m, 15, accent, "bold", "right", True)
            text(ci_col, center, f"[{l}, {h}]", 13, muted, align="right", mono=True)
            y += size
        y += 24

    line(44, y, ci_col, y, "#c9cbce", 1)
    text(44, y + 21, "Scaled tanh applies u × tanh(z) before FTA. The other methods use tanh(z) or the unmodified input.", 13, muted)
    text(44, y + 44, "Intervals use Student’s t across seeds 200–229. Paired comparisons use the same training and evaluation seeds.", 13, muted)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("cartpole_30.png"))
    args = parser.parse_args()
    levels, changes = load(args.raw)
    for bound, name, values in levels + changes:
        mean, lo, hi = interval(values)
        print(f"u={bound:4g}  {name:21}  {mean:7.2f}  [{lo:7.2f}, {hi:7.2f}]")
    fig = figure(levels, changes)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.out, dpi=144)
    print(f"Saved {args.out} from 150 matched runs.")
