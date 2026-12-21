"""Monthly loan-book simulator for synthetic lenders whose true run-off is known.

The data-generating process is deliberately richer than any estimated kernel family:
  * a mixture of contractual tenors (6..60 months) with equal-instalment (annuity)
    amortisation at a lender-specific interest rate (the estimator assumes straight-line);
  * monthly prepayment and default hazards; defaulted balances stay on the book for
    a write-off lag of 3-6 months (days-past-due write-off policy);
  * optional vintage drift in the tenor mix;
  * uneven disbursal within the quarter (the estimator assumes even spread);
  * disbursal with trend, seasonality, AR(1) deviations, and regime-specific shocks;
  * multiplicative reporting noise on the book.
"""
from __future__ import annotations

from dataclasses import dataclass

import os

import numpy as np

TENORS = np.array([6, 12, 18, 24, 36, 48, 60])  # months
CENTRES = {
    "short": np.array([0.15, 0.35, 0.25, 0.15, 0.06, 0.03, 0.01]),
    "medium": np.array([0.04, 0.10, 0.14, 0.24, 0.24, 0.14, 0.10]),
    "long": np.array([0.01, 0.03, 0.06, 0.15, 0.25, 0.25, 0.25]),
}
N_PRE = 40   # pre-sample quarters
# Upper bound of the seasonal amplitude (norm of the mean-zero quarterly effects of log disbursal).
# Estimated by calibrate_seasonality.py on data available before the first real-data forecast
# origin only (Q1 FY2019-Q4 FY2022, lockdown quarters excluded); test_core.py checks it.
SEAS_AMP_MAX = 0.354
# Sensitivity analysis only (run_seasonal_sensitivity.py, Appendix D): weight on a seasonal shape common to
# all lenders. 0 is the main design (lender-specific random shapes) and leaves every result unchanged.
# The common shape is a stylised fiscal-year-end pattern (January-March quarter strongest), not estimated
# from any lender.
SEAS_COMMON_WEIGHT = float(os.environ.get("NBFC_SEAS_COMMON_WEIGHT", "0"))
SEAS_COMMON_SHAPE = np.array([-1.0, -1.0, 0.0, 2.0]) / np.sqrt(6.0)
N_OBS = 36   # observed quarters


def annuity_balance(n, r_m, e):
    """Outstanding principal share after e instalments of an n-month annuity."""
    e = np.asarray(e)
    if r_m <= 0:
        b = 1.0 - e / n
    else:
        g = (1 + r_m)
        b = (g ** n - g ** e) / (g ** n - 1)
    return np.where(e < n, b, 0.0)


def tenor_survival(n, r_m, p, d, wlag, E):
    """Month-end outstanding share (performing + defaulted-not-yet-written-off)
    for an n-month loan, e = 0..E-1 months after the disbursal month."""
    e = np.arange(E)
    q = 1.0 - p - d
    perf = q ** e * annuity_balance(n, r_m, e)
    # defaults in month s (1..e) at balance B(s-1), kept while e - s < wlag
    bal_prev = annuity_balance(n, r_m, np.arange(E) )  # B(s-1) for s = index+1
    dflow = d * q ** np.arange(E) * bal_prev        # default in month s = idx+1
    csum = np.concatenate([[0.0], np.cumsum(dflow)])
    lo = np.clip(e - wlag + 1, 1, None)             # s from max(1, e-w+1) .. e
    hi = e
    dstock = np.where(hi >= lo, csum[hi] - csum[lo - 1], 0.0)
    return perf + dstock


@dataclass
class Lender:
    D: np.ndarray            # observed quarterly disbursal (N_OBS)
    A: np.ndarray            # observed (noisy) book
    A_true: np.ndarray
    D_all: np.ndarray        # incl. pre-sample (N_PRE + N_OBS)
    life_true: float         # true portfolio life (quarters) for loans made mid-sample
    life_by_q: np.ndarray    # true life by observed cohort quarter
    k_true: np.ndarray       # true quarterly kernel for mid-sample cohort
    mean_age_true: float
    regime: str
    drift: bool
    sigma_A: float
    params: dict


def simulate_lender(rng, regime="smooth", drift=False, sigma_A=0.01, book=None,
                    seasonal_amp=None):
    book = rng.choice(list(CENTRES)) if book is None else book
    conc = 30.0
    w0 = rng.dirichlet(conc * CENTRES[book])
    mirror = {"short": "long", "long": "short", "medium": rng.choice(["short", "long"])}[book]
    w1 = rng.dirichlet(conc * CENTRES[mirror]) if drift else w0
    r_m = rng.uniform(0.10, 0.26) / 12
    p = rng.uniform(0.0, 0.015)
    d = rng.uniform(0.0005, 0.004)
    wlag = int(rng.integers(3, 7))
    nq = N_PRE + N_OBS
    nm = 3 * nq
    # ---- quarterly disbursal --------------------------------------------------
    g = rng.uniform(0.0, 0.06)
    sig = 0.15 if regime == "volatile" else 0.03
    # seasonality: a random mean-zero direction, so no real lender's seasonal shape is used,
    # scaled by an amplitude drawn up to SEAS_AMP_MAX (calibrated on pre-origin data only).
    # Same random-number consumption as a scalar draw plus a 4-vector of normals, so every
    # non-seasonal feature of a lender is unaffected by the choice of seasonal design.
    seas_amp = rng.uniform(0.0, SEAS_AMP_MAX) if seasonal_amp is None else seasonal_amp
    z = rng.normal(0.0, 1.0, 4)
    z -= z.mean()
    if SEAS_COMMON_WEIGHT:          # sensitivity designs only; skipped in the main design
        z = (SEAS_COMMON_WEIGHT * SEAS_COMMON_SHAPE
             + (1.0 - SEAS_COMMON_WEIGHT) * z / max(np.linalg.norm(z), 1e-12))
    seas = seas_amp * z / max(np.linalg.norm(z), 1e-12)
    u = np.zeros(nq)
    eps = rng.normal(0, sig, nq)
    for t in range(1, nq):
        u[t] = 0.6 * u[t - 1] + eps[t]
    trend = g * np.arange(nq)
    shocks = np.zeros(nq)
    if regime == "shock":
        n_sh = int(rng.integers(1, 3))
        for _ in range(n_sh):
            t0 = int(rng.integers(N_PRE + 4, nq - 6))
            depth = rng.uniform(0.5, 0.95)
            shocks[t0] += np.log(1 - depth)
            rec = rng.uniform(0.3, 0.8)
            shocks[t0 + 1] += np.log(1 - depth * (1 - rec))
        tb = int(rng.integers(N_PRE + 6, nq - 4))
        trend = trend + np.where(np.arange(nq) >= tb, rng.uniform(-0.05, 0.04) * (np.arange(nq) - tb), 0.0)
    logD = np.log(1000.0) + trend + seas[np.arange(nq) % 4] + u + shocks
    Dq = np.exp(logD)
    # within-quarter split (back-loaded on average)
    wq = rng.dirichlet(60 * np.array([0.30, 0.33, 0.37]), size=nq)
    Dm = (Dq[:, None] * wq).ravel()
    # ---- tenor mix by vintage month --------------------------------------------
    m_idx = np.arange(nm)
    start_m, end_m = 3 * N_PRE, nm - 1
    frac = np.clip((m_idx - start_m) / (end_m - start_m), 0.0, 1.0)
    Wm = (1 - frac)[:, None] * w0[None, :] + frac[:, None] * w1[None, :]
    S_n = np.stack([tenor_survival(n, r_m, p, d, wlag, nm + 1) for n in TENORS])  # (7, nm+1)
    book_m = np.zeros(nm)
    for i in range(len(TENORS)):
        book_m += np.convolve(Dm * Wm[:, i], S_n[i])[:nm]
    A_true_all = book_m[2::3]  # end of each quarter
    obs = slice(N_PRE, nq)
    A_true = A_true_all[obs]
    A = A_true * np.exp(rng.normal(0, sigma_A, N_OBS))

    def kernel_for_mix(w, J=120):
        # one quarter of disbursal spread evenly across its three months
        S_mix = (w[:, None] * S_n).sum(axis=0)
        k = np.zeros(J + 1)
        for j in range(J + 1):
            # month-ends of quarter t = q+j are month 3j+2 after quarter start month
            vals = [S_mix[3 * j + 2 - mm] for mm in range(3) if 3 * j + 2 - mm < len(S_mix)]
            k[j] = np.mean(vals) if len(vals) == 3 else 0.0
        return k

    mid_month = 3 * (N_PRE + N_OBS // 2)
    k_mid = kernel_for_mix(Wm[mid_month])
    lives = np.array([kernel_for_mix(Wm[3 * (N_PRE + q)]).sum() for q in range(N_OBS)])
    L = k_mid.sum()
    mbar = float((np.arange(len(k_mid)) * k_mid).sum() / L)
    return Lender(D=Dq[obs].copy(), A=A, A_true=A_true, D_all=Dq, life_true=float(L),
                  life_by_q=lives, k_true=k_mid, mean_age_true=mbar, regime=regime,
                  drift=drift, sigma_A=sigma_A,
                  params=dict(book=book, r_m=r_m, p=p, d=d, wlag=wlag, g=g, seas_amp=seas_amp, seas=seas.tolist()))
