"""A small, separate held-out study of early learning. Run from the repo root.

    python -m experiments.early_cartpole

The seeds here are disjoint from both the archived study and the default notebook.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.paired_eval import run_one

ROOT = Path(__file__).resolve().parents[1]
ARMS = [(1, "none"), (1, "tanh"), (.01, "none"), (.01, "tanh"), (.01, "scaled_tanh")]
SEEDS = range(100, 105)


def evaluate(job):
    seed, (u, method) = job
    row = run_one("CartPole-v1", u, method, seed, 20_000, 2_000, 5, ROOT / "runs" / "early_cartpole")
    return seed, method, u, row["final"], row["diagnostics"]["dead_fraction"]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(evaluate, [(s, a) for s in SEEDS for a in ARMS]):
            print(*result, flush=True)
