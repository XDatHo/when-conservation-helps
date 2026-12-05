"""The exact tests and the bootstrap interval used for the paper's p-values.

- `paired_randomisation`: exact paired randomisation over all 2^n within-pair sign swaps
  (the epsilon control, pre-registered; one- and two-sided).
- `sign_test`: exact two-sided sign test; differences with |d| <= tau count as ties and are dropped
  (component ablations and per-particle decoder with tau = 0; rod battery with tau = 0.01 mm).
- `mann_whitney`: exact two-sided Mann-Whitney U (scipy), for unpaired comparisons.
- `bootstrap_ci`: 95% percentile interval of the mean, 20,000 resamples, rng seed 0.
"""
import itertools
from math import comb

import numpy as np
from scipy.stats import mannwhitneyu


def paired_randomisation(d):
    d = np.asarray(d, float)
    obs = d.mean()
    means = np.array([(d * s).mean() for s in itertools.product([1, -1], repeat=len(d))])
    tol = 1e-9 * max(1.0, abs(obs))  # count sign swaps that tie the observed mean despite round-off
    return {"n": len(d), "mean": obs, "positive": int((d > 0).sum()),
            "p_one": float((means >= obs - tol).mean()), "p_two": float((np.abs(means) >= abs(obs) - tol).mean())}


def sign_test(d, tau=0.0):
    d = np.asarray(d, float)
    nz = d[np.abs(d) > tau]
    n, k = len(nz), int((nz > 0).sum())
    p = min(1.0, 2 * sum(comb(n, j) for j in range(max(k, n - k), n + 1)) / 2 ** n) if n else float("nan")
    return {"n": n, "positive": k, "ties": len(d) - n, "median": float(np.median(d)), "p": p}


def mann_whitney(a, b):
    r = mannwhitneyu(a, b, alternative="two-sided", method="exact")
    return {"n_a": len(a), "n_b": len(b), "U": float(r.statistic), "p": float(r.pvalue)}


def bootstrap_ci(d, n=20000, seed=0):
    d = np.asarray(d, float)
    means = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))
