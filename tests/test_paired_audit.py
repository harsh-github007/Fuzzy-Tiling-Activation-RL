"""Run with python3 -I tests/test_paired_audit.py from a clean checkout."""
import importlib.util
import json
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "experiments" / "paired_audit.py"
spec = importlib.util.spec_from_file_location("paired_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class TestPairedAudit(unittest.TestCase):
    def test_archived_experiment(self):
        rows = audit.audit()
        archived = json.loads((audit.RESULTS / "paired.json").read_text())
        self.assertEqual(len(archived), len(rows))
        for saved, actual in zip(archived, rows):
            self.assertEqual(saved.keys(), actual.keys())
            for key, value in actual.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(saved[key], value)
                else:
                    self.assertEqual(saved[key], value)
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["environment"], r["u"]) for r in rows},
                         {(e, b) for e in ("cartpole", "lunarlander") for b in (.01, 1, 100)})
        self.assertTrue(all(abs(r["effect"]) < r["half_width"] for r in rows))

    def test_sign_flip_and_leave_out(self):
        self.assertEqual(audit.paired([0, 0, 0])["p"], 1)
        self.assertEqual(audit.paired([1] * 5)["p"], 2 / 32)
        check = audit.paired([1, 2, 3])
        self.assertEqual(check["p"], .25)
        self.assertEqual((check["loo_min"], check["loo_max"]), (1.5, 2.5))
        self.assertAlmostEqual(check["half_width"], 4.30265273 / (3 ** .5))

    def test_bad_grid_and_nonfinite_values(self):
        for curve in ([[1, 0], [1, 2]], [[1, 0]], [[1, 0], [2, float("nan")]]):
            with self.assertRaises(ValueError):
                audit.validate_curve({"config": {"steps": 2, "eval_every": 1}, "curve": curve})

    def test_missing_and_duplicate_seeds(self):
        runs = [json.loads(f.read_text()) for f in (audit.RESULTS / "raw").glob("*.json")]
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            audit.index_runs(runs + [runs[0]])
        index = audit.index_runs(runs)
        index["cartpole", "DQN-FTA (u=1, k=20)"].pop(2)
        with self.assertRaisesRegex(ValueError, "Unpaired seeds"):
            audit.compare_pairs(index)

    def test_changed_summary_rejected(self):
        runs = audit.index_runs(json.loads(f.read_text()) for f in (audit.RESULTS / "raw").glob("*.json"))
        saved = json.loads((audit.RESULTS / "summary.json").read_text())
        saved["experiments"]["cartpole"]["agents"][0]["hi"][0] += 1
        with self.assertRaisesRegex(ValueError, "Rounded value"):
            audit.check_summary(runs, saved)


if __name__ == "__main__":
    unittest.main()
