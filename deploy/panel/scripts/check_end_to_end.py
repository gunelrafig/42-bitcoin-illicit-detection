"""Run the complete fixed matrix on clearly synthetic CSVs in an isolated directory.

Real entry points, loaders, estimators, checkpoints, final scoring and reports are
executed. Only process launching is replaced by same-process runpy dispatch, to
avoid importing PyTorch hundreds of times. This never reads real project data.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    origin = Path(__file__).resolve().parents[1]
    target = Path(args.output).resolve()
    target.mkdir(parents=True, exist_ok=False)
    for directory in ('src', 'scripts'):
        shutil.copytree(origin / directory, target / directory, ignore=shutil.ignore_patterns('__pycache__'))
    raw = target / 'data/synthetic/raw'
    raw.mkdir(parents=True)
    rng = np.random.default_rng(2026)
    features, classes, edges = [], [], []
    for step in range(1, 50):
        for node in range(6):
            tx = step * 100 + node
            label = ('2', '1', 'unknown')[node % 3]
            values = rng.normal(0, 0.2, 165)
            values[:3] += 1 if label == '1' else -1
            features.append([tx, step, *values])
            classes.append([tx, label])
            edges.append([tx, step * 100 + (node + 1) % 6])
    pd.DataFrame(features).to_csv(raw / 'elliptic_txs_features.csv', header=False, index=False)
    pd.DataFrame(classes, columns=['txId', 'class']).to_csv(raw / 'elliptic_txs_classes.csv', index=False)
    pd.DataFrame(edges, columns=['txId1', 'txId2']).to_csv(raw / 'elliptic_txs_edgelist.csv', index=False)
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    old_cwd = Path.cwd()
    old_argv = sys.argv
    os.chdir(target)
    started = time.monotonic()
    import subprocess
    original_run = subprocess.run

    def dispatch(command, **kwargs):
        if command[:2] != [sys.executable, '-m']:
            return original_run(command, **kwargs)
        previous = sys.argv
        try:
            sys.argv = [command[2], *command[3:]]
            runpy.run_module(command[2], run_name='__main__')
        finally:
            sys.argv = previous
        return subprocess.CompletedProcess(command, 0)

    try:
        subprocess.run = dispatch
        with (target / 'execution.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
            common = ['--root', 'data/synthetic', '--device', 'cpu']
            dispatch([sys.executable, '-m', 'scripts.complete_experiments', *common])
            assert len(list(Path('runs').glob('*/metrics.json'))) == 90
            assert not Path('final_runs').exists()
            assert all('test' not in json.loads(p.read_text()) for p in Path('runs').glob('*/metrics.json'))
            print('VALIDATION_STAGE_PASS', flush=True)
            dispatch([sys.executable, '-m', 'scripts.complete_experiments', *common, '--final-test'])
            assert len(list(Path('final_runs').glob('*/metrics.json'))) == 90
            before = {str(p): p.read_bytes() for p in Path('final_runs').glob('*/metrics.json')}
            dispatch([sys.executable, '-m', 'scripts.finalize', '--runs', 'runs', '--output', 'final_runs',
                      '--root', 'data/synthetic', '--device', 'cpu', '--require-complete', '--final-test'])
            assert all(Path(p).read_bytes() == value for p, value in before.items())
            print('FINAL_STAGE_AND_REUSE_PASS', flush=True)
            dispatch([sys.executable, '-m', 'scripts.run_suite', '--suite', 'rolling', '--runs', 'final_runs',
                      '--root', 'data/synthetic', '--device', 'cpu', '--final-test'])
            assert len(list(Path('final_runs').glob('*/metrics.json'))) == 102
            for p in Path('final_runs').glob('rolling_*/metrics.json'):
                assert len(json.loads(p.read_text())['windows']) == 15
            dispatch([sys.executable, '-m', 'src.shift', '--runs', 'final_runs', '--output', 'final_runs/shift_summary.csv'])
            dispatch([sys.executable, '-m', 'src.plots', '--runs', 'final_runs', '--output', 'report/figures'])
            dispatch([sys.executable, '-m', 'scripts.pack_results', '--runs', 'final_runs', '--output', 'synthetic-results.zip', '--checkpoints'])
            print('ROLLING_REPORT_AND_ARCHIVE_PASS', flush=True)
        result = dict(status='PASS', synthetic=True, static_runs=90, rolling_runs=12,
                      rolling_windows_per_run=15, seconds=round(time.monotonic()-started, 2),
                      torch_version=str(torch.__version__), evidence=str(target))
        (target / 'verification.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        subprocess.run = original_run
        sys.argv = old_argv
        os.chdir(old_cwd)


if __name__ == '__main__':
    main()
