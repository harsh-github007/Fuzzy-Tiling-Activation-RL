"""Run experiments in parallel. Set --output to a new folder to train from scratch.

    python experiments/run.py quick                     # validates and resumes results/raw
    python experiments/run.py quick --output runs/new   # writes runs/new/raw
    python experiments/run.py paper reproduce           # writes results/paper/raw
"""
import argparse
import dataclasses
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from fta import train                      # noqa: E402
import configs                             # noqa: E402
from paired_audit import validate_curve    # noqa: E402


def run_name(exp, cfg):
    return f"{exp}__{cfg.label}__seed{cfg.seed}".replace(" ", "_").replace("/", "-")


def cached_runs(raw, expected):
    """Check the whole folder before spending CPU time or mixing incompatible runs."""
    expected = {run_name(exp, cfg): (exp, cfg) for exp, cfg in expected}
    cached = set()
    for path in raw.glob("*.json"):
        try:
            exp, cfg = expected[path.stem]
            row = json.loads(path.read_text())
            if row["experiment"] != exp or row["config"] != dataclasses.asdict(cfg):
                raise ValueError("Experiment or training settings differ.")
            validate_curve(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Incompatible or incomplete run {path}. Choose a new --output folder.") from exc
        cached.add(path.stem)
    return cached


def job(args):
    exp, cfg, raw = args
    name = run_name(exp, cfg)
    path = raw / f"{name}.json"
    res = train(cfg); res["experiment"] = exp
    validate_curve(res)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(res, allow_nan=False))
    temp.replace(path)
    return name, f"{res['seconds']}s, final {res['curve'][-1][1]:.1f}"


def jobs(mode, which):
    if mode == "quick":
        exps, seeds = configs.quick(), configs.QUICK_SEEDS
    else:
        exps = configs.paper(); seeds = {k: configs.PAPER_SEEDS.get(k, 10) for k in exps}
        exps = {k: [dataclasses.replace(c, steps=configs.PAPER_STEPS) for c in v] for k, v in exps.items()}
    if which != "all":
        exps = {which: exps[which]}
    return [(e, dataclasses.replace(c, seed=s)) for e, cs in exps.items() for s in range(seeds[e]) for c in cs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("quick", "paper"), default="quick")
    parser.add_argument("which", nargs="?", default="all", help="experiment name or all")
    parser.add_argument("--output", type=Path, help="results folder to create or resume")
    args = parser.parse_args()
    output = args.output or ROOT / ("results" if args.mode == "quick" else "results/paper")
    raw = output / "raw"
    expected = jobs(args.mode, "all")
    names = sorted({exp for exp, _ in expected})
    if args.which not in ["all", *names]:
        parser.error(f"choose all or one of {', '.join(names)} for {args.mode}")
    raw.mkdir(parents=True, exist_ok=True)
    try:
        cached = cached_runs(raw, expected)
    except ValueError as exc:
        parser.error(str(exc))
    selected = jobs(args.mode, args.which)
    todo = [(e, c, raw) for e, c in selected if run_name(e, c) not in cached]
    todo.sort(key=lambda j: j[1].env != "CartPole-v1")
    print(f"{output}: {len(selected) - len(todo)} verified cached runs, {len(todo)} to train.", flush=True)
    print(f'Analyze with python experiments/analyze.py --output "{output}"', flush=True)
    if not todo:
        return
    with Pool(min(len(todo), int(os.environ.get("WORKERS", os.cpu_count() or 1)))) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(job, todo), 1):
            print(f"[{i}/{len(todo)}] {name}: {msg}", flush=True)


if __name__ == "__main__":
    main()
