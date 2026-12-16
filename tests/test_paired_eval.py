"""Python with torch, NumPy and Gymnasium, from the repository root.

    python -m unittest discover -s tests -p 'test_paired_eval.py'
"""
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gymnasium as gym
import torch

from experiments import paired_eval as paired
from fta import DQNConfig, FTA, train
from fta.agent import build_network


class PairedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.options = dict(env="CartPole-v1", bound=0.01, norm="none", seed=19, steps=200,
                            eval_every=20, eval_episodes=2, out_dir=self.temp.name, warmup=40)

    def run_case(self, **changes):
        return paired.run_one(**{**self.options, **changes})

    def test_evaluation_does_not_change_training(self):
        row = self.run_case()
        original = train(DQNConfig(**row["config"]))
        self.assertEqual(row["episodes"], original["episodes"])
        self.assertEqual(row["train_curve"], [[t, v if v == v else None] for t, v in original["curve"]])
        self.assertEqual(row["final"], fmean(score for _, score in row["curve"][-2:]))
        for (_, score), episodes in zip(row["curve"], row["eval_returns"]):
            self.assertEqual(score, fmean(episodes))

    def test_matched_rollouts_and_unit_bound_identity(self):
        normal = self.run_case(bound=1.0, norm="tanh")
        scaled = self.run_case(bound=1.0, norm="scaled_tanh")
        for key in ("eval_seeds", "train_curve", "eval_returns", "diagnostics"):
            self.assertEqual(normal[key], scaled[key])
        seeds = {s for group in normal["eval_seeds"] for s in group}
        self.assertEqual(len(seeds), 20)
        self.assertGreaterEqual(min(seeds), 2**32)
        self.assertTrue(seeds.isdisjoint(s for group in paired._schedule(20, 10, 2) for s in group))

    def test_policy_mode_and_probe_restored(self):
        q = build_network(DQNConfig(), 4, 2)
        counts = paired._TileCounts()
        with gym.make("CartPole-v1") as env:
            paired._evaluate(q, env, [123], counts)
        self.assertTrue(q.training)
        seen = counts.scalars
        self.assertGreater(seen, 0)
        q(torch.zeros(1, 4))
        self.assertEqual(counts.scalars, seen)

    def test_diagnostics_include_negative_fuzzy_tiles(self):
        counts = paired._TileCounts()
        counts.observe(FTA(-10, 10, 4), (), torch.tensor([[0., 0., 0., 0., -2., 1., 0., 0.]]))
        self.assertEqual(counts.fractions(), {
            "dead_fraction": 0.5, "nonzero_fraction": 0.25, "negative_fraction": 0.125,
        })

    def test_checked_resume_and_tamper_rejection(self):
        row = self.run_case()
        with patch.object(paired, "train", side_effect=AssertionError("unexpected retraining")):
            self.assertEqual(row, self.run_case())
            with self.assertRaisesRegex(ValueError, "settings"):
                self.run_case(steps=400)
            path, = Path(self.temp.name).glob("*.json")
            row["eval_returns"][-1].pop()
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "invalid evaluation"):
                self.run_case()

    def test_bad_schedule_fails_before_training(self):
        for change in ({"eval_every": 30}, {"warmup": 200}, {"seed": -1}, {"eval_episodes": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_case(**change)


if __name__ == "__main__":
    unittest.main()
