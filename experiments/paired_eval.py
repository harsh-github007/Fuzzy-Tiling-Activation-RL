"""Paired, held-out policy evaluation for FTA. Run from the repository root.

    from experiments.paired_eval import run_one
    row = run_one("CartPole-v1", 0.01, "tanh", 10, 50_000, 2_500, 5, "runs/paired")

Pass the same seed, training budget and evaluation schedule to each method.
The returned curve is greedy evaluation. The original exploratory training
metric is retained separately as train_curve. Never mix the two in one analysis.
"""
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import gymnasium as gym
import numpy as np
import torch

from fta import DQNConfig, FTA, train

# Change if the model, training or evaluation semantics change.
PROTOCOL = "fta-paired-greedy-v1"
METHODS = ("none", "tanh", "scaled_tanh")


def run_path(out_dir, env, bound, norm, seed):
    """Location of a single completed run. Use a new directory for each study."""
    return Path(out_dir) / f"{env}__{norm}__u{bound:g}__seed{seed}.json"


def _schedule(seed, checkpoints, episodes):
    # Training uses uint32 seeds. Give every evaluation a distinct high word
    # and retain the training seed in the low word. No training RNG is sampled.
    return [[((i * episodes + j + 1) << 32) + seed for j in range(episodes)]
            for i in range(checkpoints)]


class _TileCounts:
    """Pool over scalar features and visited states on the final evaluation rollout."""

    def __init__(self):
        self.scalars = self.dead = self.tiles = self.nonzero = self.negative = 0

    def observe(self, layer, inputs, output):
        tiles = output.reshape(-1, layer.tiles)
        active = tiles != 0
        self.scalars += len(tiles)
        self.dead += int((~active.any(dim=1)).sum())
        self.tiles += tiles.numel()
        self.nonzero += int(active.sum())
        self.negative += int((tiles < 0).sum())

    def fractions(self):
        return {"dead_fraction": self.dead / self.scalars,
                "nonzero_fraction": self.nonzero / self.tiles,
                "negative_fraction": self.negative / self.tiles}


@torch.inference_mode()
def _evaluate(q, env, seeds, counts=None):
    """Freeze the policy for whole, independently reset episodes with epsilon zero."""
    was_training = q.training
    handle = None
    returns = []
    try:
        q.eval()
        if counts is not None:
            layer = next(m for m in q.modules() if isinstance(m, FTA))
            handle = layer.register_forward_hook(counts.observe)
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            while True:
                state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = int(q(state).argmax())
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
    finally:
        if handle is not None:
            handle.remove()
        q.train(was_training)
    return returns


def _endpoint(curve):
    return fmean(value for _, value in curve[-max(1, len(curve) // 5):])


def _read_cached(path, expected):
    """Reject stale budgets, schedules, dependency changes and incomplete data."""
    try:
        row = json.loads(path.read_text())
        if any(row[key] != value for key, value in expected.items()):
            raise ValueError("settings or software differ")
        cfg = expected["config"]
        steps = list(range(cfg["eval_every"], cfg["steps"] + 1, cfg["eval_every"]))
        scores = row["eval_returns"]
        if len(scores) != len(steps) or any(
            len(group) != expected["eval_episodes"] or not all(map(isfinite, group))
            for group in scores
        ):
            raise ValueError("invalid evaluation episodes")
        if row["curve"] != [[t, fmean(group)] for t, group in zip(steps, scores)]:
            raise ValueError("evaluation curve differs from episode returns")
        if row["final"] != _endpoint(row["curve"]):
            raise ValueError("invalid endpoint")
        if [t for t, value in row["train_curve"] if value is None or isfinite(value)] != steps:
            raise ValueError("invalid training curve")
        for name in ("dead_fraction", "nonzero_fraction", "negative_fraction"):
            if not 0 <= row["diagnostics"][name] <= 1:
                raise ValueError("invalid diagnostic")
        if not isfinite(row["seconds"]) or not isinstance(row["episodes"], int):
            raise ValueError("invalid training metadata")
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot reuse {path} ({exc}). Use a new output directory or inspect this file.") from exc
    return row


def run_one(env, bound, norm, seed, steps, eval_every, eval_episodes, out_dir, *, warmup=1000):
    """Train or reuse one complete run. Partial runs restart on interruption.

    The exploratory scaled_tanh arm uses u * tanh(z) before FTA, giving its input
    the same range as the tiling. FTA's original 1 - distance amplitude remains
    scale-dependent and can still be negative for eta > 1.
    """
    if env not in ("CartPole-v1", "LunarLander-v3") or norm not in METHODS:
        raise ValueError("Choose CartPole-v1 or LunarLander-v3 and a supported FTA method.")
    if not isfinite(bound) or bound <= 0:
        raise ValueError("Use a finite positive tiling bound.")
    if any(type(n) is not int for n in (seed, steps, eval_every, eval_episodes, warmup)):
        raise ValueError("Seed, budgets and episode counts must be integers.")
    if not (0 <= seed < 2**32 and 0 <= warmup < steps and eval_episodes >= 1
            and eval_every >= 1 and steps % eval_every == 0):
        raise ValueError("Use a uint32 seed, warmup < steps, at least one episode and a positive "
                         "evaluation interval dividing the training budget.")

    cfg = DQNConfig(env=env, bound=float(bound), norm=norm, seed=seed, steps=steps, warmup=warmup,
                    eval_every=eval_every, label=f"FTA {norm} (u={bound:g})")
    schedule = _schedule(seed, steps // eval_every, eval_episodes)
    versions = {"torch": str(torch.__version__), "gymnasium": gym.__version__, "numpy": np.__version__}
    if env == "LunarLander-v3":
        import Box2D
        versions["box2d"] = Box2D.__version__
    expected = {"protocol": PROTOCOL, "config": asdict(cfg), "eval_episodes": eval_episodes,
                "eval_seeds": schedule, "versions": versions}
    path = run_path(out_dir, env, bound, norm, seed)
    if path.exists():
        return _read_cached(path, expected)
    path.parent.mkdir(parents=True, exist_ok=True)

    curve, scores = [], []
    counts = _TileCounts()
    with gym.make(env) as eval_env:
        def checkpoint(step, q):
            returns = _evaluate(q, eval_env, schedule[len(scores)], counts if step == steps else None)
            scores.append(returns)
            curve.append([step, fmean(returns)])

        training = train(cfg, on_checkpoint=checkpoint)

    # Early checkpoints can precede the first completed training episode.
    recent = [[t, value if isfinite(value) else None] for t, value in training["curve"]]
    row = {**expected, "curve": curve, "eval_returns": scores, "final": _endpoint(curve),
           "train_curve": recent, "episodes": training["episodes"], "seconds": training["seconds"],
           "diagnostics": counts.fractions()}
    data = json.dumps(row, allow_nan=False, indent=2)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return row
