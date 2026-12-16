"""Rebuild a self-contained Colab notebook with the current project's trainer.

Run from the repository root with python notebooks/build_paired_notebook.py.
No notebook library, git checkout at runtime, or precomputed results are needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from textwrap import dedent


BASE_REV = "72571dd7191b458db47e28c558a18323e9eac69d"
SOURCE_FILES = ("fta/__init__.py", "fta/layers.py", "fta/agent.py", "experiments/paired_eval.py")
HERE = Path(__file__).resolve().parent


def build(root):
    cells = []

    def add(kind, name, content, **meta):
        source = dedent(content).strip() + "\n"
        cell = dict(cell_type=kind, id=name, source=source.splitlines(keepends=True),
                    metadata={**meta, "id": name})
        if kind == "code":
            compile(source, name, "exec")
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    def md(name, content, **meta):
        add("markdown", name, content, **meta)

    def code(name, content, **meta):
        add("code", name, content, **meta)

    md("introduction", f"""
        # Does tanh make FTA less sensitive to its tiling bound?

        Compare **plain FTA** and **tanh before FTA** at the reference bound $u=1$ and one extreme bound.
        Both agents get the same training budget, initialization seed and held-out evaluation seeds.
        Their training trajectories may differ.

        **In Colab** select a CPU runtime and choose **Runtime → Run all**. The default is a one-seed
        wiring check. To repeat the early CartPole study, change the first form to **early_cartpole**
        and run all cells again. Use **pilot** for a longer comparison with fresh seeds.
        The last cell saves a ZIP containing raw runs, source code, settings, CSV tables and a chart.

        This notebook includes the training code and starts with empty results.
        It extends [Raj and Shaik’s repository at {BASE_REV[:7]}](https://github.com/harsh-github007/Fuzzy-Tiling-Activation-RL/tree/{BASE_REV}).
        The original project reports rolling returns during exploratory training.
        Here the primary outcome is **greedy return in a separate environment**, so compare methods
        within this notebook. Keep these scores separate from the published table.
    """)

    md("choose", """
        ## 1. Choose the budget

        | Preset | Training steps per agent | Paired seeds | Checkpoints × episodes per run | Total training steps |
        |---|---:|---:|---:|---:|
        | smoke | 2,500 | 1 | 5 × 1 | 10,000 |
        | early_cartpole | 20,000 | 5 | 10 × 5 | 500,000 |
        | pilot | 50,000 | 5 | 20 × 5 | 1,000,000 |
        | custom | editable | editable | 20 × editable | calculated below |

        **early_cartpole** fixes CartPole, seeds 100–104 and the two bounds 1 and 0.01.
        It runs plain FTA and tanh at both bounds, plus scaled tanh at 0.01. These 25 runs
        include 1,250 evaluation episodes. Scores average the ten episodes at 18,000 and
        20,000 steps. Matching the protocol does not guarantee identical scores across systems.
        Other presets show totals for the two standard methods.

        For longer runs enable **SAVE_TO_DRIVE**. This asks for Google Drive access in Colab and
        saves each completed run under **My Drive / FTA paired evaluation**.
        With this off, files last only as long as the runtime. Restarting an incomplete run
        retrains that one agent from step zero.

        **ADD_SCALED_TANH** adds $u\\tanh(z)$ at the extreme bound only.
        It equals ordinary tanh at $u=1$. Scaling the input to fit the tiling range
        does not rescale the fuzzy edge formula $1-d$. This is an exploratory control.
    """)

    code("settings", '''
        #@title Experiment settings
        PRESET = "smoke" #@param ["smoke", "early_cartpole", "pilot", "custom"]
        #@markdown The early_cartpole preset overrides the next four fields.
        ENV = "CartPole-v1" #@param ["CartPole-v1", "LunarLander-v3"]
        EXTREME = "0.01" #@param ["0.01", "100"]
        FIRST_SEED = 0 #@param {type:"integer"}
        ADD_SCALED_TANH = False #@param {type:"boolean"}
        SAVE_TO_DRIVE = False #@param {type:"boolean"}
        DOWNLOAD_ZIP = True #@param {type:"boolean"}
        #@markdown The following three fields apply only to the custom preset.
        CUSTOM_STEPS = 100000 #@param {type:"integer"}
        CUSTOM_SEEDS = 10 #@param {type:"integer"}
        CUSTOM_EVAL_EPISODES = 5 #@param {type:"integer"}

        # Invalidate every downstream result, including after a failed settings edit.
        completed_steps = set()
        def require_step(required):
            if required not in completed_steps:
                raise RuntimeError("Settings changed or a step was skipped. Choose Runtime → Run all.")

        if PRESET == "early_cartpole":
            ENV, EXTREME, FIRST_SEED, ADD_SCALED_TANH = "CartPole-v1", "0.01", 100, True
        budgets = {
            "smoke": (2500, 1, 5, 1),
            "early_cartpole": (20_000, 5, 10, 5),
            "pilot": (50_000, 5, 20, 5),
            "custom": (CUSTOM_STEPS, CUSTOM_SEEDS, 20, CUSTOM_EVAL_EPISODES),
        }
        steps, seed_count, checkpoints, eval_episodes = budgets[PRESET]
        if any(type(x) is not int or x < 1 for x in [steps, seed_count, eval_episodes]):
            raise ValueError("Steps, seed count and evaluation episodes must be positive integers.")
        if type(FIRST_SEED) is not int or FIRST_SEED < 0 or FIRST_SEED + seed_count > 2**32:
            raise ValueError("All seed numbers must be integers from zero through 2**32 - 1.")
        if steps <= 1000 or steps % checkpoints:
            raise ValueError(f"Choose more than 1,000 steps, divisible by {checkpoints}.")
        if ENV not in ("CartPole-v1", "LunarLander-v3") or EXTREME not in ("0.01", "100"):
            raise ValueError("Select the environment and extreme bound from the lists.")
        extreme = float(EXTREME)
        bounds = [1.0, extreme]
        arms = [(u, mode) for u in bounds for mode in ["none", "tanh"]]
        if ADD_SCALED_TANH:
            arms.append((extreme, "scaled_tanh"))
        seeds = list(range(FIRST_SEED, FIRST_SEED + seed_count))
        schedule = [(seed, u, mode) for seed in seeds for u, mode in arms]
        eval_every = steps // checkpoints
        n_jobs = len(schedule)
        print(f"{ENV} · {PRESET} · {n_jobs:,} runs · {n_jobs * steps:,} training steps")
        print(f"{n_jobs * checkpoints * eval_episodes:,} additional greedy evaluation episodes")
        print(f"Seed numbers {seeds[0]} through {seeds[-1]} · bounds {bounds}")
        if seed_count == 1:
            print("One seed checks execution only. No confidence intervals or ranking.")
        if checkpoints * eval_episodes > 200 or n_jobs * steps >= 2_000_000:
            print("Large experiment. Consider persistent storage and multiple sessions.")
        completed_steps.add("settings")
    ''', cellView="form")

    md("setup", """
        ## 2. Prepare the runtime

        The setup uses the runtime’s PyTorch, NumPy, SciPy and Matplotlib, and installs
        Gymnasium when needed. Only LunarLander needs the extra Box2D dependencies.
        Versions are recorded with each experiment. A change of training code or training
        dependencies creates a fresh cache. Plotting and statistics updates can reuse the runs.
    """)

    code("dependencies", '''
        #@title Check dependencies
        require_step("settings")
        completed_steps.intersection_update({"settings"})
        import hashlib
        import importlib
        import json
        import platform
        import subprocess
        import sys
        import tempfile
        import time
        from importlib import metadata
        from pathlib import Path

        def package_version(name):
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                return None

        if sys.version_info < (3, 10):
            raise RuntimeError("Use a Python 3.10 or newer runtime.")
        packages = ["torch", "numpy", "scipy", "matplotlib", "gymnasium"]
        required = []
        if package_version("gymnasium") != "1.3.0":
            if "gymnasium" in sys.modules:
                raise RuntimeError("Restart the runtime and run this notebook first to use Gymnasium 1.3.0.")
            required.append("gymnasium==1.3.0")
        if ENV == "LunarLander-v3":
            packages.extend(["Box2D", "pygame-ce"])
            if package_version("Box2D") != "2.3.10":
                required.append("Box2D==2.3.10")
            if not package_version("pygame-ce"):
                required.append("pygame-ce>=2.1.3")
        if required:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *required], check=True)
            importlib.invalidate_caches()
        versions = {name: package_version(name) for name in packages}
        versions["python"] = platform.python_version()
        if not all(versions.values()):
            raise RuntimeError("Missing packages. Use the standard Colab CPU runtime or install " +
                               ", ".join(name for name, version in versions.items() if version is None))
        print(json.dumps(versions, indent=2))
        import gymnasium as gym
        with gym.make(ENV) as check_env:
            check_env.reset(seed=0)
        completed_steps.add("dependencies")
    ''', cellView="form")

    md("included-code", """
        ### Included source

        Expand these cells to inspect the FTA layer, DQN training loop and evaluation code.
        This snapshot is independent of future GitHub changes. To update it, edit the project
        files and rebuild with `python notebooks/build_paired_notebook.py`.
    """, heading_collapsed=True)

    files = {name: (root / name).read_text(encoding="utf-8") for name in SOURCE_FILES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    for i, (name, source) in enumerate(files.items()):
        body = "files = {}\n" if i == 0 else ""
        literal = ("r'''" + source + "'''") if "'''" not in source else repr(source)
        code("source-" + str(i), "#@title " + name + "\n" + body +
             f"files[{name!r}] = {literal}\n", cellView="form")

    md("training", """
        ## 3. Train and evaluate

        The first 1,000 steps collect experience. Each agent uses 20 tiles, a 64-unit
        hidden layer and no separate target network. At each checkpoint the network
        acts greedily in a separate environment. Evaluation episodes never enter replay.

        After the first new run, the estimate uses measured time on this CPU. Episode
        lengths vary, so allow extra time. Use the same settings and **Run all** again
        to resume completed runs. Increasing the seed count can reuse existing seeds.
    """)

    code("prepare", '''
        #@title Verify the trainer and prepare result storage
        require_step("dependencies")
        completed_steps.intersection_update({"settings", "dependencies"})
        source_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if source_digest != "__HASH__":
            raise RuntimeError("Source check failed. Rebuild the notebook from the project files.")
        if "fta_source_root" not in globals():
            fta_source_root = Path(tempfile.mkdtemp(prefix="fta_source_"))
        if "fta" in sys.modules and Path(sys.modules["fta"].__file__).parent != fta_source_root / "fta":
            raise RuntimeError("A different fta module is loaded. Restart the runtime and run all.")
        for name, source in files.items():
            path = fta_source_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        (fta_source_root / "experiments/__init__.py").touch()
        if str(fta_source_root) not in sys.path:
            sys.path.insert(0, str(fta_source_root))
        from experiments import paired_eval
        if Path(paired_eval.__file__) != fta_source_root / "experiments/paired_eval.py":
            raise RuntimeError("Another project is loaded. Restart the runtime and run all.")
        if SAVE_TO_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            storage = Path("/content/drive/MyDrive/FTA paired evaluation")
        else:
            storage = Path.cwd() / "fta_paired_results"

        def fingerprint(data):
            return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

        training = dict(env=ENV, steps=steps, eval_every=eval_every, eval_episodes=eval_episodes)
        training_versions = {k: v for k, v in versions.items() if k not in ("scipy", "matplotlib")}
        protocol = dict(training=training, versions=training_versions, source_sha256=source_digest,
                        base_commit="__BASE__", device="cpu")
        manifest = dict(protocol, versions=versions, seeds=seeds, arms=arms, preset=PRESET)
        project_dir = storage / fingerprint(protocol)
        raw_dir = project_dir / "raw"
        report_dir = project_dir / fingerprint(manifest)
        raw_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"Runs saved to {raw_dir}")
        print(f"Source SHA-256 {source_digest}")
        completed_steps.add("storage")
    '''.replace("__HASH__", digest).replace("__BASE__", BASE_REV), cellView="form")

    code("run", '''
        #@title Run all selected seeds
        require_step("storage")
        completed_steps.difference_update({"training", "analysis", "plot"})
        runs = {}
        raw_files = []
        elapsed = []

        def job_path(seed, u, mode):
            return paired_eval.run_path(raw_dir, ENV, u, mode, seed)

        remaining = sum(not job_path(*job).exists() for job in schedule)
        print(f"{remaining} runs to train. Checking saved results for the rest.", flush=True)
        for i, (seed, u, mode) in enumerate(schedule, 1):
            path = job_path(seed, u, mode)
            cached = path.exists()
            if not cached:
                print(f"[{i}/{n_jobs}] Starting seed {seed} · u={u:g} · {mode} · {steps:,} steps", flush=True)
            start = time.monotonic()
            record = paired_eval.run_one(**training, bound=u, norm=mode, seed=seed, out_dir=raw_dir)
            runs[seed, u, mode] = record
            raw_files.append(path)
            status = "resumed"
            if not cached:
                elapsed.append(time.monotonic() - start)
                remaining -= 1
                status = f"{elapsed[-1]:.1f} s"
            estimate = ""
            if remaining and elapsed:
                minutes = remaining * sum(elapsed) / len(elapsed) / 60
                estimate = f" · about {minutes:.1f} min left"
            print(f"[{i}/{n_jobs}] seed {seed} · u={u:g} · {mode} · "
                  f"final {record['final']:.1f} · {status}{estimate}", flush=True)
        completed_steps.add("training")
    ''', cellView="form")

    md("analysis", """
        ## 4. Read the paired results

        Each seed contributes **one score per method and bound**, the mean greedy return
        over the last fifth of checkpoints. The reference is plain FTA at the same bound.

        - **Tanh gain** subtracts the plain score from the tanh score. Positive favors tanh.
        - **Bound gap** subtracts the score at $u=1$ from the score at the extreme bound,
          separately for each method. A negative gap means lower return at the extreme.
        - **Change in gain** subtracts the gain at $u=1$ from the gain at the extreme bound.
          This equals the tanh gap minus the plain gap. It can be positive simply because
          tanh scores worse at $u=1$. Check the gain at the extreme before claiming a benefit.
        - **Scaled gain** is an optional comparison against plain FTA at the extreme bound.

        The dots are individual training seeds. Bars show 95% Student’s t intervals across
        paired seed differences when at least two seeds are available. With few seeds the
        estimates can be unstable. An interval crossing zero does not establish equivalence.
        These exploratory intervals have no multiple-comparison correction.
    """)

    code("compare", '''
        #@title Validate matching, compute differences and export tables
        require_step("training")
        completed_steps.difference_update({"analysis", "plot"})
        import csv
        import numpy as np
        from scipy.stats import t

        def save_csv(name, rows):
            with (report_dir / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        def interval(values):
            if len(values) < 2:
                return None, None
            half = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
            return np.mean(values) - half, np.mean(values) + half

        if set(runs) != set(schedule) or len(runs) != len(schedule):
            raise RuntimeError("The experiment is incomplete. Run all selected seeds first.")
        scores = {}
        seed_rows, pair_rows = [], []
        for seed in seeds:
            reference = runs[seed, 1.0, "none"]
            for u, mode in arms:
                r = runs[seed, u, mode]
                if r["eval_seeds"] != reference["eval_seeds"]:
                    raise ValueError(f"Evaluation seeds differ for training seed {seed}.")
                if [s for s, _ in r["curve"]] != list(range(eval_every, steps + 1, eval_every)):
                    raise ValueError("Unexpected evaluation schedule.")
                values = np.array([x for _, x in r["curve"]], dtype=float)
                score = float(values[-max(1, checkpoints // 5):].mean())
                if not np.isfinite(values).all() or not np.isclose(score, r["final"]):
                    raise ValueError("Missing or inconsistent returns.")
                scores[seed, u, mode] = score
                seed_rows.append(dict(seed=seed, bound=u, norm=mode, final=score, **r["diagnostics"]))
            gain = {u: scores[seed, u, "tanh"] - scores[seed, u, "none"] for u in bounds}
            pair = dict(seed=seed, tanh_gain_reference=gain[1.0], tanh_gain_extreme=gain[extreme],
                        plain_bound_gap=scores[seed, extreme, "none"] - scores[seed, 1.0, "none"],
                        tanh_bound_gap=scores[seed, extreme, "tanh"] - scores[seed, 1.0, "tanh"],
                        change_in_gain=gain[extreme] - gain[1.0])
            if ADD_SCALED_TANH:
                pair["scaled_gain_extreme"] = scores[seed, extreme, "scaled_tanh"] - scores[seed, extreme, "none"]
            pair_rows.append(pair)
        contrasts = list(pair_rows[0])[1:]
        summary = []
        print(f"{'Paired contrast':<24} {'Mean':>9}     95% interval")
        for metric in contrasts:
            values = [row[metric] for row in pair_rows]
            mean = float(np.mean(values))
            low, high = interval(values)
            summary.append(dict(metric=metric, n=len(values), mean=mean, lower95=low, upper95=high))
            label = f"[{low:+.2f}, {high:+.2f}]" if low is not None else "unavailable with one seed"
            print(f"{metric:<24} {mean:+9.2f}     {label}")
        save_csv("scores.csv", seed_rows)
        save_csv("paired_seeds.csv", pair_rows)
        save_csv("contrasts.csv", summary)
        completed_steps.add("analysis")
    ''', cellView="form")

    code("figure", '''
        #@title Plot greedy learning curves and paired effects
        require_step("analysis")
        completed_steps.discard("plot")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter

        colors = {"none":"#465367", "tanh":"#007a76", "scaled_tanh":"#b75715"}
        styles = {"none":"--", "tanh":"-", "scaled_tanh":":"}
        names = {"none":"Plain FTA", "tanh":"tanh + FTA", "scaled_tanh":"Scaled tanh + FTA"}
        fig = plt.figure(figsize=(11, 8.5), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
        left = fig.add_subplot(grid[0, 0])
        right = fig.add_subplot(grid[0, 1], sharey=left)
        effects = fig.add_subplot(grid[1, :])
        title = "Single-seed check" if len(seeds) == 1 else f"{len(seeds)} paired seeds"
        fig.suptitle(f"{ENV}  /  {title}  /  {steps:,} training steps per run", fontsize=14)
        for ax, u in zip([left, right], bounds):
            ax.set_title(f"Bound u = {u:g}", loc="left", fontweight="bold")
            for b, mode in arms:
                if b != u:
                    continue
                y = np.array([[value for _, value in runs[s, u, mode]["curve"]] for s in seeds])
                x = np.arange(1, checkpoints + 1) * eval_every
                ax.plot(x, y.mean(axis=0), styles[mode], color=colors[mode], lw=2.25, label=names[mode])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k"))
            ax.set_xlabel("Training steps")
            ax.legend(frameon=False, fontsize=9)
            ax.grid(axis="y", alpha=0.2)
        left.set_ylabel("Mean greedy return")
        effects.axvline(0, lw=1, color="#8892a1")
        for position, row in enumerate(summary):
            ys = position + np.linspace(-0.12, 0.12, len(seeds)) if len(seeds) > 1 else [position]
            effects.scatter([d[row["metric"]] for d in pair_rows], ys, s=27,
                            alpha=0.65, color="#007a76", label="Seed" if position == 0 else None)
            if row["lower95"] is not None:
                effects.errorbar(row["mean"], position, xerr=row["mean"] - row["lower95"],
                                 fmt="D", color="#21344a", capsize=4, ms=5,
                                 label="Mean and 95% interval" if position == 0 else None)
        labels = ["Tanh gain, u = 1", f"Tanh gain, u = {extreme:g}", "Plain bound gap", "Tanh bound gap",
                  "Change in gain", f"Scaled gain, u = {extreme:g}"]
        effects.set_yticks(range(len(summary)), labels[:len(summary)])
        effects.set_ylim(len(summary) - 0.5, -0.5)
        effects.set_xlabel("Paired change in return")
        effects.legend(loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, ncol=2)
        for ax in [left, right, effects]:
            ax.spines[["right", "top"]].set_visible(False)
        fig.savefig(report_dir / "paired_results.png", dpi=160)
        plt.show()
        plt.close(fig)
        completed_steps.add("plot")
    ''', cellView="form")

    md("sparsity", """
        ### What happened to the representation?

        The final evaluation records how often a scalar maps to all zeros (**dead**),
        how many individual tiles have a nonzero value (**active**) and how many are
        negative. The last quantity matters when the fuzzy width is greater than one.
        The project's original FTA computes $1-d$ inside that width, so $d>1$ can yield
        a negative value. These are diagnostics of the states each policy visited.
    """)

    code("diagnostics", '''
        #@title Average diagnostic fractions over seeds
        require_step("plot")
        print(f"{'u':>6}  {'Method':<20} {'Return':>9} {'Dead':>9} {'Active':>9} {'Negative':>10}")
        for u, mode in arms:
            rows = [row for row in seed_rows if row["bound"] == u and row["norm"] == mode]
            def avg(key):
                return np.mean([row[key] for row in rows])
            print(f"{u:6g}  {names[mode]:<20} {avg('final'):9.2f} "
                  f"{avg('dead_fraction'):9.2%} {avg('nonzero_fraction'):9.2%} "
                  f"{avg('negative_fraction'):10.2%}")
    ''', cellView="form")

    md("export", """
        ## 5. Save the experiment

        The ZIP contains only the requested runs. Keep **manifest.json** with the CSV tables.
        For additional pilot seeds, select custom and increase **CUSTOM_SEEDS**, using
        the same first seed, steps, episodes and storage. If the automatic download
        is blocked, use the Colab Files pane and download the printed ZIP path.
    """)

    code("zip", '''
        #@title Bundle the exact source, raw returns, summary tables and plot
        require_step("plot")
        import zipfile
        archive = storage / f"fta_{ENV}_{PRESET}_{fingerprint(manifest)}.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name in ("manifest.json", "scores.csv", "paired_seeds.csv", "contrasts.csv", "paired_results.png"):
                bundle.write(report_dir / name, name)
            for path in raw_files:
                bundle.write(path, "raw/" + path.name)
            for name, source in files.items():
                bundle.writestr("source/" + name, source)
        print(f"Saved {archive}  ({archive.stat().st_size / 1024:.0f} KiB)")
        if DOWNLOAD_ZIP:
            try:
                from google.colab import files as colab_files
            except ImportError:
                print("Outside Colab, open the ZIP directly from the path above.")
            else:
                colab_files.download(str(archive))
    ''', cellView="form")
    return dict(
        cells=cells, nbformat=4, nbformat_minor=5,
        metadata={
            "colab": {"name": "paired_eval.ipynb", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=HERE / "paired_eval.ipynb")
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.root), indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"Wrote {args.output}")
