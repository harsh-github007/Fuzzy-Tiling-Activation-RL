"""Regression checks for selecting, resuming and summarising experiments without training."""
import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import analyze, run


class TestRuns(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.raw = self.output / "raw"
        self.raw.mkdir()
        self.jobs = run.jobs("quick", "cartpole")
        self.exp, self.cfg = self.jobs[0]

    def save(self, cfg):
        data = {"experiment": self.exp, "config": dataclasses.asdict(cfg),
                "curve": [[i, 1.0] for i in range(cfg.eval_every, cfg.steps + 1, cfg.eval_every)]}
        path = self.raw / (run.run_name(self.exp, cfg) + ".json")
        path.write_text(json.dumps(data))
        return path

    def test_checked_in_runs_match_quick(self):
        self.assertEqual(len(run.cached_runs(ROOT / "results/raw", run.jobs("quick", "all"))), 57)

    def test_quick_and_paper_cannot_share_cartpole_cache(self):
        path = self.save(self.cfg)
        self.assertEqual(run.cached_runs(self.raw, self.jobs), {path.stem})
        with self.assertRaisesRegex(ValueError, "--output"):
            run.cached_runs(self.raw, run.jobs("paper", "all"))

    def test_incomplete_or_changed_runs_are_preserved_and_rejected(self):
        path = self.save(dataclasses.replace(self.cfg, lr=0.02))
        row = json.loads(path.read_text())
        for content in (path.read_text(), "{", json.dumps({**row, "config": dataclasses.asdict(self.cfg),
                                                           "curve": row["curve"][:-1]})):
            path.write_text(content)
            with self.assertRaisesRegex(ValueError, "--output"):
                run.cached_runs(self.raw, self.jobs)
            self.assertEqual(path.read_text(), content)

    def test_analysis_uses_only_selected_directory_and_rejects_mixed_budgets(self):
        with self.assertRaisesRegex(ValueError, "No runs"):
            analyze.load(self.output)
        self.save(self.cfg)
        self.save(dataclasses.replace(self.cfg, seed=1))
        self.assertEqual(set(analyze.load(self.output)), {"cartpole"})
        self.save(dataclasses.replace(self.cfg, seed=1, steps=500_000))
        with self.assertRaisesRegex(ValueError, "Mixed training settings"):
            analyze.load(self.output)


if __name__ == "__main__":
    unittest.main()
