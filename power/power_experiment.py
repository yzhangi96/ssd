"""Power curves experiment; saves results."""
from __future__ import annotations
import os
os.environ.setdefault('OMP_PROC_BIND', 'FALSE')
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from power.data_simulation import (
    D,
    P,
    SIZES,
    TRIALS,
    REP_START,
    SIGNALS,
    METHODS,
    C_GRID,
    C,
    DIRECTION,
    SEEDS,
    dataset,
    score,
)
from methods.ssd_null import fit_null_ssd
from methods.ssd_functions import SSD


def save_checkpoint(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def select_penalties(x, y, trial):
    seed = int(np.random.SeedSequence([SEEDS['cv'], 3, REP_START+trial]).generate_state(1)[0])
    result = SSD(
        x,
        y,
        loss='squared',
        intercept=False,
        outcome_intercepts=False,
        matrix_format='dense',
    ).cv_fit(
        c_grid=C_GRID,
        seed=seed,
        n_folds=3,
        n_jobs=1,
        n_threads=1,
        lmda_path_size=100,
        min_ratio=.01,
        tol=1e-7,
        max_iters=100000,
    )
    frame = result['cv_results']
    if not frame.status.eq('ok').all():
        raise RuntimeError('One or more SSD CV paths failed.')
    curves = []
    for _, row in frame.iterrows():
        lambdas, losses = np.asarray(row.lambda_path), np.asarray(row.avg_cv_losses)
        assert len(lambdas) == len(losses)
        assert np.isfinite(lambdas).all() and np.isfinite(losses).all()
        curves.append(dict(c=float(row.c), lmda=float(row.best_lambda),
            cv_loss=float(row.best_cv_loss), best_idx=int(row.best_idx)))
    best = min(curves, key=lambda item: item['cv_loss'])
    selected = {'SSD': best}
    for method, c in [('GL', 1.), ('SL', 1/np.sqrt(D))]:
        selected[method] = next(item for item in curves if np.isclose(item['c'], c, rtol=0, atol=1e-15))
    return selected


def one_cell(generated, trial, m, signal):
    x, y0, theta, xx, eps = generated
    x = x[:m]
    y = y0[:m]+signal*x[:, 0, None]*DIRECTION
    selected = select_penalties(x, y, trial)
    rows, estimates = [], {}
    for method in METHODS:
        choice = selected[method]
        pair = choice['c'], choice['lmda']
        if pair not in estimates:
            result = fit_null_ssd(
                x,
                y,
                0,
                pair[0],
                [pair[1]],
                C,
                tol=1e-9,
                newton_tol=1e-10,
                max_iters=200000,
                screen_rule="strong",
                check_kkt=True,
            )
            estimates[pair] = (
                result['betas_total'].T,
                result['null_fit']['target_group_weight'],
            )
        estimate, weight = estimates[pair]
        calculated = score(estimate, theta, xx, eps, signal)
        rows.append(dict(m=m, rep=REP_START+trial, trial=trial, signal=signal, method=method,
            **calculated, c=pair[0], lmda=pair[1], cv_loss=choice['cv_loss'],
            a=pair[1]*D*np.sqrt(m), upper_boundary=choice['best_idx']==0,
            lower_boundary=choice['best_idx']==99, scaled_risk_per_row=m*calculated['nuisance_risk']/(P-1),
            target_group_weight=weight, comparator_reused=False, design='moderate'))
    return {'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=TRIALS)
    parser.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    parser.add_argument('--output', type=Path, default=REPO/'runs/power_n500')
    args = parser.parse_args()
    if not 1 <= args.trials <= TRIALS or len(set(args.sizes)) != len(args.sizes):
        parser.error('Use 1--1000 trials and distinct training sizes.')
    args.sizes = sorted(args.sizes)
    output = args.output.resolve()
    rows = []
    for trial in range(args.trials):
        started = time.monotonic()
        checkpoint = output/'checkpoints'/f'{trial:04d}.json'
        bundle = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(cells={})
        generated = None
        for m in args.sizes:
            for signal in SIGNALS:
                key = f'{m}:{signal:g}'
                if key not in bundle['cells']:
                    if generated is None:
                        generated = dataset(trial)
                    bundle['cells'][key] = one_cell(generated, trial, m, signal)
                    save_checkpoint(checkpoint, bundle)
                rows.extend(bundle['cells'][key]['rows'])
        print(f'Trial {trial+1}/{args.trials} complete ({time.monotonic()-started:.1f}s)', flush=True)
    assert len(rows) == args.trials*len(args.sizes)*len(SIGNALS)*len(METHODS)
    assert len({(r['trial'], r['m'], r['signal'], r['method']) for r in rows}) == len(rows)
    temporary = output/'replicates.csv.tmp'
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output/'replicates.csv')


if __name__ == '__main__':
    main()
