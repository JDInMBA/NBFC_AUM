"""Forecasters: univariate and distributed-lag benchmarks, disbursal models, the kernel
(structural) forecast, its hybrid residual correction, and global machine-learning models.

All functions take the history up to origin T (1-indexed quarters 1..T) and return
forecasts for T+1..T+H.
"""
from __future__ import annotations

import warnings

import numpy as np

from .estimate import Fit, fit_best
from .kernel import carry, convolve

warnings.filterwarnings("ignore")
H = 4
HORIZONS = (1, 2, 4)


# --------------------------------------------------------------------------- univariate
def f_rw(A, H=H):
    return np.full(H, A[-1])


def f_drift(A, H=H):
    g = np.mean(np.diff(np.log(A[-5:])))
    return A[-1] * np.exp(g * np.arange(1, H + 1))


def f_ets(A, H=H):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    m = ExponentialSmoothing(np.log(A), trend="add", damped_trend=True,
                             initialization_method="estimated").fit()
    return np.exp(m.forecast(H))


def f_arima(A, H=H):
    from statsmodels.tsa.arima.model import ARIMA
    y = np.log(A)
    best, best_aic = None, np.inf
    for order in [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]:
        try:
            r = ARIMA(y, order=order, trend="t").fit()
            if r.aic < best_aic:
                best, best_aic = r, r.aic
        except Exception:
            continue
    return np.exp(best.forecast(H))


# --------------------------------------------------------------------------- disbursal models
def d_seasonal_naive(D, H=H):
    """Same quarter last year scaled by trailing year-on-year growth of the 4-quarter sum."""
    D = np.asarray(D, float)
    G = D[-4:].sum() / D[-8:-4].sum()
    out = np.empty(H)
    ext = list(D)
    for i in range(H):
        ext.append(ext[-4] * G)
        out[i] = ext[-1]
    return out


def d_ets(D, H=H):
    """Per-lender exponential smoothing of log disbursal: damped additive trend and additive
    quarterly seasonality (a stronger statistical disbursal model than the seasonal-naive rule).
    Falls back to the seasonal-naive rule if the fit fails."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    try:
        m = ExponentialSmoothing(np.log(np.asarray(D, float)), trend="add", damped_trend=True,
                                 seasonal="add", seasonal_periods=4,
                                 initialization_method="estimated").fit()
        out = np.exp(m.forecast(H))
        if np.all(np.isfinite(out)):
            return out
    except Exception:
        pass
    return d_seasonal_naive(D, H)


# --------------------------------------------------------------------------- distributed lag
def f_adl(D_hist, A, D_future):
    """A_t = c + a A_{t-1} + b0 D_t + b1 D_{t-1}; iterated with a disbursal path."""
    y = A[1:]
    X = np.column_stack([np.ones(len(y)), A[:-1], D_hist[1:], D_hist[:-1]])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    out, a_prev, d_prev = [], A[-1], D_hist[-1]
    for d in D_future:
        a = beta @ np.array([1.0, a_prev, d, d_prev])
        out.append(max(a, 1e-6))
        a_prev, d_prev = a, d
    return np.array(out)


# --------------------------------------------------------------------------- kernel forecasts
def fit_origin(D_hist, A_hist, events=None, families=("P1", "P1v"), n_best=3, n_random=1, seed=0):
    best, fits = fit_best(D_hist, A_hist, families=families, events=events, n_best=n_best,
                          n_random=n_random, rng=np.random.default_rng(seed))
    return best, fits


def structural_forecast(fit: Fit, D_hist, D_future):
    path = convolve(fit.theta, np.concatenate([D_hist, D_future]), fit.spec, g0=fit.g0, pi=fit.pi)
    return path[len(D_hist):]


def ar_rho(e):
    e = np.asarray(e)
    return float(np.clip((e[1:] @ e[:-1]) / max(e[:-1] @ e[:-1], 1e-12), 0.0, 0.95))


def hybrid_forecast(fit: Fit, D_hist, D_future):
    e = fit.resid
    rho = ar_rho(e)
    h = np.arange(1, len(D_future) + 1)
    return structural_forecast(fit, D_hist, D_future) * np.exp(rho ** h * e[-1])


def carry_ratios(fit: Fit, D_hist, A_T, H=H):
    """log(carry_{T,h} / A_T), h = 1..H: share of the future book already locked in."""
    c = carry(fit.theta, D_hist, fit.spec, H, g0=fit.g0, pi=fit.pi)
    # carry is computed on the model path; rescale by the last fitted residual so that
    # the ratio is relative to the reported book
    c = c * np.exp(fit.resid[-1])
    return np.log(np.maximum(c, 1e-9) / A_T)


# --------------------------------------------------------------------------- features
def fq(t):
    """Fiscal quarter (0 = Apr-Jun) of 1-indexed observed quarter t (sample starts in Q1)."""
    return (t - 1) % 4


def base_features(D, A, T):
    """Scale-free features at origin T (1-indexed) from D_1..D_T, A_1..A_T."""
    lA = np.log(A[:T])
    lD = np.log(np.maximum(D[:T], 1e-6))
    dbar = np.log(np.mean(D[T - 4:T]))
    f = {}
    for l in range(1, 7):
        f[f"gA{l}"] = lA[T - l] - lA[T - l - 1]
    for l in range(8):
        f[f"dD{l}"] = lD[T - 1 - l] - dbar
        f[f"rD{l}"] = D[T - 1 - l] / A[T - 1]
    f["yoyD"] = np.log(D[T - 4:T].sum() / D[T - 8:T - 4].sum())
    f["fq"] = fq(T)
    return f


def a_features(D, A, T, h, known_future=None, kfeat=None):
    f = base_features(D, A, T)
    f["fq_target"] = fq(T + h)
    if known_future is not None:
        for i in range(1, h + 1):
            f[f"fD{i}"] = known_future[i - 1] / A[T - 1]
        for i in range(h + 1, H + 1):
            f[f"fD{i}"] = 0.0
    if kfeat is not None:
        for i in range(1, H + 1):
            f[f"carry{i}"] = kfeat["carry"][i - 1]
        f["kz"] = kfeat["life"] * D[T - 1] / A[T - 1]
    return f


def d_features(D, A, T, i):
    f = base_features(D, A, T)
    f["fq_target"] = fq(T + i)
    f["h"] = i
    return f
