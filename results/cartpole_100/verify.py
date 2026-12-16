"""Recompute the Stage 1 CartPole tables from the frozen TPU archive.

Run python -IB verify.py with NumPy and SciPy installed. This reads the data
beside this script, without training, extracting files or importing archived code.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
ARCHIVE = "FTA-Bounds-tpu-100of100-complete.zip"
SHA256 = "7840e0783fe5b4588e3522d44b40ef87ea74e8f086c6c41a0f09bd67ed65bc51"
PUBLISHED = ("methods.csv", "contrasts.csv", "robustness.csv", "paired_seeds.csv", "paired_results.png")
ARMS = ["plain_1", "tanh_1", "plain_0.01", "tanh_0.01", "scaled_0.01",
        "plain_100", "tanh_100", "scaled_100"]
METRICS = ["dead_fraction", "nonzero_fraction", "negative_fraction"]
PRIMARY = "plain_range_minus_tanh_range"
SEEDS = np.arange(10000, 10100)
STEPS = np.arange(2500, 300001, 2500)
CRITICAL = t.ppf(.975, len(SEEDS) - 1)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_archive(z):
    check(z.testzip() is None, "ZIP integrity check failed")
    for name in PUBLISHED:
        data = (HERE / name).read_bytes()
        if name.endswith(".csv"):
            data = data.replace(b"\r\n", b"\n")  # support Git's automatic newline conversion
        check(data == z.read(name), f"Published {name} differs from the archive")
    manifest = json.loads(z.read("manifest.json"))
    plan = json.loads(z.read("plan.json"))
    cfg = manifest["config"]
    check(plan["config"] == cfg and plan["protocol"] == manifest["protocol"]
          and plan["protocol"]["primary"] == PRIMARY, "Plan and manifest disagree")
    check(manifest["status"] == "complete" and plan["target"] == manifest["target_per_method"]
          == manifest["completed_per_method"] == 100, "Incomplete study")
    check(cfg["arms"] == ARMS and cfg["diagnostics"] == METRICS
          and cfg["steps"] == 300000 and cfg["interval"] == 2500
          and cfg["episodes"] == 5 and cfg["final_episodes"] == 25, "Unexpected study configuration")
    batches = manifest["batches"]
    check([b["first"] for b in batches] == list(range(10000, 10100, 20))
          and all(len(b["segment_seconds"]) == 120 and b["used"] == b["batch_size"] == 20
                  for b in batches), "Incomplete batch coverage")
    code = {Path(name).name: z.read(name).decode("utf-8") for name in z.namelist()
            if name.startswith("source/") and name.endswith(".py") and not name.endswith("__init__.py")}
    check(hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest() == cfg["source_sha256"],
          "Source snapshot digest mismatch")
    with np.load(io.BytesIO(z.read("evaluations.npz")), allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["seeds"], SEEDS)
        np.testing.assert_array_equal(arrays["steps"], STEPS)
        np.testing.assert_array_equal(arrays["arms"], ARMS)
        np.testing.assert_array_equal(arrays["metrics"], METRICS)
        bank = arrays["probe_states"]
        check(bank.shape == (512, 4) and np.isfinite(bank).all()
              and hashlib.sha256(bank.tobytes()).hexdigest() == cfg["probe_sha256"], "Invalid probe bank")
        data = {}
        for key, shape in {"scores": (100, 8, 120, 5), "test_scores": (100, 8, 25),
                           "diagnostics": (100, 8, 120, 3), "probe": (100, 8, 3)}.items():
            x = data[key] = arrays[key].astype(np.float64)
            check(x.shape == shape and np.isfinite(x).all(), f"Invalid {key}")
            if "scores" in key:
                check(np.all((x >= 1) & (x <= 500) & (x == np.rint(x))), f"Invalid returns in {key}")
            else:
                check(np.all((x >= 0) & (x <= 1)), f"Invalid fractions in {key}")
    return data


def summarize(values):
    mean, sd = values.mean(), values.std(ddof=1)
    half = CRITICAL * sd / np.sqrt(len(values))
    return dict(n=len(values), mean=mean, low95=mean-half, high95=mean+half,
                median=np.median(values), sd=sd)


def comparisons(scores):
    """Construct ranges and differences separately for each matched seed."""
    arms = dict(zip(ARMS, scores.T))
    # At u = 1 the ordinary and scaled tanh functions coincide.
    plain, tanh, scaled = [np.column_stack([arms[prefix + "_0.01"], arms[reference],
                                           arms[prefix + "_100"]])
                           for prefix, reference in (("plain", "plain_1"), ("tanh", "tanh_1"),
                                                     ("scaled", "tanh_1"))]
    metrics = {}
    for name, x in (("plain", plain), ("tanh", tanh), ("scaled", scaled)):
        metrics[name + "_range"] = np.ptp(x, axis=1)
        metrics[name + "_mean"] = x.mean(axis=1)
        metrics[name + "_worst"] = x.min(axis=1)
    diff = tanh - plain
    contrasts = {
        PRIMARY: metrics["plain_range"] - metrics["tanh_range"],
        "tanh_vs_plain_mean": diff.mean(axis=1),
        "tanh_vs_plain_worst": metrics["tanh_worst"] - metrics["plain_worst"],
        "tanh_vs_plain_0.01": diff[:, 0], "tanh_vs_plain_1": diff[:, 1],
        "tanh_vs_plain_100": diff[:, 2],
        "scaled_vs_tanh_0.01": scaled[:, 0] - tanh[:, 0],
        "scaled_vs_tanh_100": scaled[:, 2] - tanh[:, 2],
        "scaled_vs_plain_0.01": scaled[:, 0] - plain[:, 0],
        "scaled_vs_plain_reference": scaled[:, 0] - plain[:, 1],
        "scaled_0.01_vs_plain_100": scaled[:, 0] - plain[:, 2],
    }
    return metrics, contrasts


def compare_table(z, name, expected):
    """Check every cell, including row labels, comparison roles and intervals."""
    saved = csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8")))
    for index, (row, wanted) in enumerate(zip(saved, expected, strict=True), start=2):
        location = f"{name}.csv row {index}"
        check(row.keys() == wanted.keys(), f"Unexpected columns in {location}")
        for key, value in wanted.items():
            if isinstance(value, str):
                check(row[key] == value, f"Unexpected {key} in {location}")
            else:
                check(abs(float(row[key]) - value) < 1e-8, f"Incorrect {key} in {location}")


def verify_tables(z, scores, test_scores, diagnostics, probe):
    curves = scores.mean(axis=-1)
    final = test_scores.mean(axis=-1)
    metrics, effects = comparisons(final)
    columns = {**dict(zip(ARMS, final.T)), **metrics, **effects}

    def fractions(prefix, values):
        return {prefix + key: v for key, v in zip(METRICS, values)}

    compare_table(z, "methods", (
        dict(method=arm, **summarize(final[:, j]), **fractions("probe_", probe[:, j].mean(axis=0)),
             **fractions("trajectory_", diagnostics[:, j, -1].mean(axis=0)))
        for j, arm in enumerate(ARMS)))
    compare_table(z, "scores", (
        dict(seed=seed, method=arm, test_return=final[i, j], **fractions("probe_", probe[i, j]),
             **fractions("trajectory_", diagnostics[i, j, -1]))
        for i, seed in enumerate(SEEDS) for j, arm in enumerate(ARMS)))
    compare_table(z, "paired_seeds", (
        dict(seed=seed, **{k: values[i] for k, values in columns.items()})
        for i, seed in enumerate(SEEDS)))
    compare_table(z, "robustness", (dict(metric=k, **summarize(x)) for k, x in metrics.items()))
    compare_table(z, "contrasts", (
        dict(contrast=k, role="primary" if k == PRIMARY else "exploratory", **summarize(x))
        for k, x in effects.items()))
    compare_table(z, "learning_curves", (
        dict(method=arm, step=step, **summarize(curves[:, j, k]),
             **fractions("trajectory_", diagnostics[:, j, k].mean(axis=0)))
        for j, arm in enumerate(ARMS) for k, step in enumerate(STEPS)))
    milestones = []
    baseline = comparisons(curves[:, :, 0])[1]
    for step in (2500, 50000, 300000):
        checkpoint = comparisons(curves[:, :, step // 2500 - 1])[1]
        for key, values in checkpoint.items():
            meta = dict(step=step, contrast=key, role="exploratory")
            milestones.append(dict(meta, comparison="checkpoint", **summarize(values)))
            if step != 2500:
                milestones.append(dict(meta, comparison="change_from_2500", **summarize(values - baseline[key])))
    compare_table(z, "milestones", milestones)
    return summarize(effects[PRIMARY])


def main():
    archive = (HERE / ARCHIVE).read_bytes()
    check(hashlib.sha256(archive).hexdigest() == SHA256, "Unexpected archive SHA-256")
    with ZipFile(io.BytesIO(archive)) as z:
        primary = verify_tables(z, **verify_archive(z))
    print("Verified 100 matched seeds, 800 policies, 480,000 checkpoint episodes and 20,000 final episodes.")
    print("Recomputed all seven CSV tables, including 11 paired contrasts. Published CSVs and PNG match.")
    print(f"Plain range minus tanh range = {primary['mean']:+.2f} "
          f"(95% paired t interval {primary['low95']:+.2f} to {primary['high95']:+.2f}).")


if __name__ == "__main__":
    main()
