"""Simulate the mixed-support power setting."""
import numpy as np
from scipy.linalg import helmert
from scipy.stats import chi2

D, P, N = 10, 201, 500
SIZES = [100, 150, 200, 250]
TRIALS, REP_START = 1000, 30000
SIGNALS, METHODS = [0., .3], ['SSD', 'GL', 'SL']
ALPHA = .10
# Preserve the historical operation order used for the archived power run.
C_GRID = np.r_[.9/np.sqrt(D), np.geomspace(1/np.sqrt(D), 1., 5), 1.1]
C = helmert(D)
DIRECTION = np.r_[1/np.sqrt(2), -1/np.sqrt(2), np.zeros(D-2)]
V = DIRECTION @ C.T
SINGLETON_ROWS = np.arange(51, P)
SINGLETON_TASKS = (SINGLETON_ROWS - 51) % D
SEEDS = dict(training=2026102703, training_extension=2026102806,
             coefficients=2026102901, inference=2026102704,
             inference_extension=2026110201, cv=2026102705)


def coefficients(rep):
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['coefficients'], rep]))
    signs = np.array([rng.permutation(np.r_[np.ones(5), -np.ones(5)]) for _ in range(50)])
    block = signs*(.25+.5*rng.random((50, D)))
    block *= np.sqrt(2.5/np.sum(block**2, axis=1))[:, None]
    theta = np.zeros((P, D))
    theta[1:51] = block
    theta[SINGLETON_ROWS, SINGLETON_TASKS] = 1.
    return theta


def dataset(trial):
    """Preserve historical random draw order, arithmetic, and nested samples."""
    rep = REP_START+trial
    old_theta = np.zeros((P, D))
    old_theta[1:51] = .5
    old_theta[SINGLETON_ROWS, SINGLETON_TASKS] = 1.
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['training'], 3, rep]))
    x0 = np.column_stack([np.tile([1., -1.], 50), rng.normal(size=(100, P-1))])
    noise0 = rng.normal(size=(100, D))+np.sqrt(.5)*rng.normal(size=(100, 1))
    y0 = x0 @ old_theta+noise0
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['training_extension'], 3, rep]))
    x1 = np.column_stack([np.tile([1., -1.], 75), rng.normal(size=(150, P-1))])
    noise1 = rng.normal(size=(150, D))+np.sqrt(.5)*rng.normal(size=(150, 1))
    y1 = x1 @ old_theta+noise1
    x = np.vstack([x0, x1])
    theta = coefficients(rep)
    y = np.vstack([y0, y1])+x @ (theta-old_theta)
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['inference'], 3, rep]))
    xs, errors = [rng.normal(size=(100, P-1))], [rng.normal(size=(100, D-1))]
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['inference_extension'], rep]))
    for _ in range(4):
        xs.append(rng.normal(size=(100, P-1)))
        errors.append(rng.normal(size=(100, D-1)))
    return x, y, theta, np.vstack(xs), np.vstack(errors)


def statistic(psi):
    mean = psi.mean(0)
    centered = psi-mean
    covariance = centered.T @ centered/len(psi)
    return float(len(psi)*mean @ np.linalg.solve(covariance, mean))


def score(estimate, theta, xx, eps, signal):
    error = (estimate[1:]-theta[1:]) @ C.T
    psi = eps-xx @ error+signal*V
    value = statistic(psi)
    pvalue = float(chi2.sf(value, D-1))
    answer = dict(nuisance_risk=float(np.sum(error**2)), statistic=value,
        pvalue_chi2=pvalue, reject_chi2=int(pvalue <= ALPHA),
        target_null_violation=float(np.linalg.norm(estimate[0] @ C.T)),
        dense_risk=float(np.sum(error[:50]**2)), singleton_risk=float(np.sum(error[50:]**2)),
        direction_variance=float(V @ (np.eye(D-1)+error.T @ error) @ V), n_infer=N)
    for n in (100, 200, 300, 400):
        old = statistic(psi[:n])
        answer[f'original_n{n}_statistic'] = old
        answer[f'original_n{n}_reject_chi2'] = int(chi2.sf(old, D-1) <= ALPHA)
    return answer
