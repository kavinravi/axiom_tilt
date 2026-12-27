"""Run five matched text/no-text seeds, then produce the corrected aggregate report.

Run from the repository root. Each seed is a full 16-walk pipeline. The original
configuration is fixed; this is retrospective re-evaluation, not clean reselection.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/revision'


def run_config(path):
    cfg = json.loads(path.read_text())
    log = OUT / f'{cfg["exp_id"]}.log'
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with log.open('a') as f:
        for command in [
            ['experiments/run_all_walks.py', str(path), '1', '16'],
            ['experiments/backtest_full_period.py', str(path)],
        ]:
            subprocess.run([sys.executable, '-u', *command], cwd=ROOT, env=env,
                           stdout=f, stderr=subprocess.STDOUT, check=True)
    return cfg['exp_id']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'status.json').write_text(json.dumps({'status': 'running', 'pid': os.getpid()}))
    try:
        subprocess.run([sys.executable, 'experiments/revision_baselines.py'], cwd=ROOT, check=True)
        paths = [ROOT / f'experiments/configs/revision/{v}_seed{s}.json'
                 for s in range(42, 47) for v in ['text', 'notext']]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for name in pool.map(run_config, paths):
                print('Completed', name, flush=True)
        subprocess.run([sys.executable, 'paper/scripts/revision_stats.py'], cwd=ROOT, check=True)
    except Exception as e:
        (OUT / 'status.json').write_text(json.dumps({'status': 'failed', 'error': str(e)}))
        raise
    (OUT / 'status.json').write_text(json.dumps({'status': 'complete'}))


if __name__ == '__main__':
    main()
