"""Train the matched short-horizon study. Run with python run_sample.py."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source' if (ROOT/'source').is_dir() else ROOT.parents[1]))
from experiments.paired_eval import run_one

SEEDS = range(200, 230)
ARMS = [(1, 'none'), (1, 'tanh'), (.01, 'none'), (.01, 'tanh'), (.01, 'scaled_tanh')]
def run(job):
    seed, (bound, method), output = job
    data = run_one('CartPole-v1',bound,method,seed,2500,500,5,output)
    return seed, method, bound, data['final'], data['seconds']

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/cartpole_30/raw"))
    args = parser.parse_args()
    if args.out.resolve() == (ROOT / 'raw').resolve():
        parser.error("Choose a fresh output folder. The bundled raw data are preserved.")
    jobs = [(s, a, args.out) for s in SEEDS for a in ARMS]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, item in enumerate(pool.map(run,jobs),1):
            print(f'{i}/{len(jobs)} ({time.monotonic()-start:.0f}s)',*item,flush=True)
