"""Non-linear least-squares estimation of the run-off kernel on log book."""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .kernel import N_THETA, Events, Spec, convolve, portfolio_life

LAM_MAX = 0.6
BOUNDS = {
    "P1": ([1.0, 0.0], [80.0, LAM_MAX]),
    "P2": ([1.0, 1.0, 0.0, 0.0], [12.0, 80.0, 1.0, LAM_MAX]),
    "P1v": ([1.0, -0.08, 0.0], [80.0, 0.08, LAM_MAX]),
}
G0_BOUNDS = (-0.10, 0.30)

GRIDS = {
    "P1": list(itertools.product([3, 6, 10, 16, 24, 40], [0.0, 0.03, 0.1, 0.25])),
    "P2": list(itertools.product([1.5, 4, 8], [10, 20, 40, 70], [0.15, 0.5], [0.0, 0.05])),
    "P1v": list(itertools.product([4, 8, 16, 32], [-0.03, 0.0, 0.03], [0.0, 0.05, 0.15])),
}


@dataclass
class Fit:
    family: str
    theta: np.ndarray
    g0: float
    pi: float | None
    spec: Spec
    rmse: float
    bic: float
    resid: np.ndarray       # log A - log Ahat
    fitted: np.ndarray
    n_params: int

    def life(self, cohort=None):
        c = self.spec.c_mid if cohort is None else cohort
        return portfolio_life(self.theta, self.family, cohort=c, c_mid=self.spec.c_mid)


def _unpack(p, family, est_pi):
    k = N_THETA[family]
    theta = p[:k]
    g0 = p[k]
    pi = p[k + 1] if est_pi else None
    return theta, g0, pi


def fit_kernel(D, A, family="P1", J=120, events: Events | None = None, n_best=3,
               n_random=2, rng=None, c_mid=None, starts=None):
    """Fit family to observed (D_1..D_n, A_1..A_n). Returns Fit."""
    D = np.asarray(D, float)
    A = np.asarray(A, float)
    n = len(A)
    events = Events() if events is None else events
    c_mid = (n + 1) / 2.0 if c_mid is None else c_mid
    spec = Spec(family=family, J=J, c_mid=c_mid, events=events)
    est_pi = events.morat is not None and events.pi is None
    lo, hi = list(BOUNDS[family][0]), list(BOUNDS[family][1])
    lo += [G0_BOUNDS[0]]
    hi += [G0_BOUNDS[1]]
    if est_pi:
        lo += [0.0]
        hi += [1.0]
    lo, hi = np.array(lo), np.array(hi)
    logA = np.log(A)

    def resid(p):
        th, g0, pi = _unpack(p, family, est_pi)
        m = convolve(th, D, spec, g0=g0, pi=pi)
        return logA - np.log(np.maximum(m, 1e-9))

    g_init = float(np.clip(np.log(np.mean(D[4:8]) / np.mean(D[:4])) / 4.0, -0.05, 0.2)) if n >= 8 else 0.02
    if starts is None:
        cand = []
        for g in GRIDS[family]:
            p = list(g) + [g_init] + ([0.5] if est_pi else [])
            cand.append(np.clip(np.array(p, float), lo + 1e-9, hi - 1e-9))
        costs = [np.sum(resid(p) ** 2) for p in cand]
        order = np.argsort(costs)[:n_best]
        starts = [cand[i] for i in order]
        rng = np.random.default_rng(0) if rng is None else rng
        for _ in range(n_random):
            starts.append(lo + (hi - lo) * rng.uniform(0.05, 0.95, size=len(lo)))
    best = None
    for s in starts:
        try:
            r = least_squares(resid, np.clip(s, lo + 1e-9, hi - 1e-9), bounds=(lo, hi),
                              x_scale="jac", max_nfev=600)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    th, g0, pi = _unpack(best.x, family, est_pi)
    res = best.fun
    k = len(best.x)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    bic = float(n * np.log(np.mean(res ** 2)) + k * np.log(n))
    fitted = A / np.exp(res)
    sp = copy.deepcopy(spec)
    return Fit(family, np.array(th, float), float(g0), None if pi is None else float(pi),
               sp, rmse, bic, res, fitted, k)


def fit_best(D, A, families=("P1", "P1v"), **kw):
    fits = {f: fit_kernel(D, A, family=f, **kw) for f in families}
    best = min(fits.values(), key=lambda f: f.bic)
    return best, fits


def block_bootstrap(fit: Fit, D, n_boot=200, block=4, seed=1, n_random=1, life_cohorts=None):
    """Moving-block residual bootstrap: refit on Ahat * exp(resampled residuals)."""
    rng = np.random.default_rng(seed)
    e = fit.resid - fit.resid.mean()
    n = len(e)
    out = []
    base = np.concatenate([fit.theta, [fit.g0]] + ([[fit.pi]] if (fit.spec.events.morat is not None and fit.spec.events.pi is None) else []))
    for b in range(n_boot):
        idx = []
        while len(idx) < n:
            s = rng.integers(0, n - block + 1)
            idx.extend(range(s, s + block))
        eb = e[np.array(idx[:n])]
        Ab = fit.fitted * np.exp(eb)
        fb = fit_kernel(D, Ab, family=fit.family, J=fit.spec.J, events=fit.spec.events,
                        c_mid=fit.spec.c_mid, n_best=2, n_random=n_random,
                        rng=np.random.default_rng(seed * 1000 + b))
        # also try the full-sample estimate as a start
        fb2 = fit_kernel(D, Ab, family=fit.family, J=fit.spec.J, events=fit.spec.events,
                         c_mid=fit.spec.c_mid, starts=[base])
        fb = fb if fb.bic <= fb2.bic else fb2
        rec = {"theta": fb.theta, "g0": fb.g0, "pi": fb.pi}
        if life_cohorts is not None:
            rec["life"] = [fb.life(c) for c in life_cohorts]
        out.append(rec)
    return out
