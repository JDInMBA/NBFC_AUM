"""Run-off kernel and the stock-flow convolution that links disbursal to the loan book.

Time convention
---------------
Observed quarters are indexed t = 1..n, and t also denotes calendar time (in quarters)
at the *end* of quarter t. Disbursal D_t is made during (t-1, t]. A loan made in month
m = 1, 2, 3 of quarter t-j (mid-month) is j + u quarters old at the end of quarter t,
with u in {5/6, 1/2, 1/6}.

Kernel families (all parameters have an economic reading)
---------------------------------------------------------
P1  : S(a) = max(0, 1 - a/T) exp(-lam a)                       theta = (T, lam)
P2  : S(a) = [w max(0,1-a/T1) + (1-w) max(0,1-a/T2)] exp(-lam a) theta = (T1, T2, w, lam)
P1v : P1 with tenor drifting by vintage c: T_c = T0 exp(b (c - c_mid))
                                                                theta = (T0, b, lam)
Quarterly kernel: k_j = mean_u S(j + u). Portfolio life L = sum_j k_j.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

SUB = np.array([5 / 6, 1 / 2, 1 / 6])  # ages (in quarters) of month-1/2/3 loans at quarter end
T_MIN, T_MAX = 1.0, 80.0

N_THETA = {"P1": 2, "P2": 4, "P1v": 3}


def survival(a, theta, family="P1", cohort=None, c_mid=0.0):
    """Share of a rupee lent that is still outstanding at age a (quarters)."""
    a = np.maximum(np.asarray(a, float), 0.0)
    if family == "P1":
        T, lam = theta
        sched = np.clip(1.0 - a / T, 0.0, None)
    elif family == "P2":
        T1, T2, w, lam = theta
        sched = w * np.clip(1.0 - a / T1, 0.0, None) + (1.0 - w) * np.clip(1.0 - a / T2, 0.0, None)
    elif family == "P1v":
        T0, b, lam = theta
        if cohort is None:
            cohort = np.full_like(a, c_mid)
        T = np.clip(T0 * np.exp(b * (np.asarray(cohort, float) - c_mid)), T_MIN, T_MAX)
        sched = np.clip(1.0 - a / T, 0.0, None)
    else:
        raise ValueError(f"unknown family {family}")
    return sched * np.exp(-lam * a)


def tenor_of(theta, family, cohort, c_mid):
    """Effective (longest) contractual tenor in quarters for a cohort."""
    if family == "P1":
        return theta[0]
    if family == "P2":
        return max(theta[0], theta[1])
    T0, b, _ = theta
    return float(np.clip(T0 * np.exp(b * (cohort - c_mid)), T_MIN, T_MAX))


def quarterly_kernel(theta, family="P1", J=120, cohort=None, c_mid=0.0):
    """k_0..k_J for a cohort (cohort only matters for P1v)."""
    ages = np.arange(J + 1)[:, None] + SUB[None, :]
    coh = None if cohort is None else np.full_like(ages, cohort, dtype=float)
    return survival(ages, theta, family, cohort=coh, c_mid=c_mid).mean(axis=1)


def portfolio_life(theta, family="P1", cohort=None, c_mid=0.0, J=400):
    return float(quarterly_kernel(theta, family, J, cohort, c_mid).sum())


def mean_age(theta, family="P1", cohort=None, c_mid=0.0, J=400):
    k = quarterly_kernel(theta, family, J, cohort, c_mid)
    return float((np.arange(J + 1) * k).sum() / k.sum())


@dataclass
class Events:
    """Known events entering the convolution structurally.

    morat : (m0, m1) calendar window (quarters) during which repayment clocks are paused
    pi    : share of loans that took the moratorium (None -> estimated)
    acq   : (t_a, B) acquired seasoned book of size B at the end of quarter t_a
    """
    morat: Optional[tuple] = None
    pi: Optional[float] = None
    acq: Optional[tuple] = None


@dataclass
class Spec:
    family: str = "P1"
    J: int = 120
    c_mid: float = 0.0
    events: Events = field(default_factory=Events)


def full_disbursal(D, J, g0, level=None):
    """Prepend a geometric backcast of pre-sample disbursal.

    For t < 1: D_t = Dbar (1+g0)^(t - 2.5), where Dbar is the mean of the first four
    observed quarters (centred at t = 2.5). Returns array indexed by t = 1-J .. n.
    """
    D = np.asarray(D, float)
    lvl = np.mean(D[:4]) if level is None else level
    pre_t = np.arange(1 - J, 1)
    pre = lvl * (1.0 + g0) ** (pre_t - 2.5)
    return np.concatenate([pre, D])


def convolve(theta, D, spec: Spec, g0=0.0, pi=None, n_out=None):
    """Model loan book A_t for t = 1..n_out given disbursal D_1..D_n (n_out <= n).

    A_t = sum_j k_j(c = t-j) D_{t-j}, with the moratorium pause (eq. 5 in the paper) and a
    seasoned acquired book where specified.
    """
    D = np.asarray(D, float)
    n = len(D) if n_out is None else n_out
    J = spec.J
    Dfull = full_disbursal(D, J, g0)  # index i <-> t = i + 1 - J
    t = np.arange(1, n + 1, dtype=float)[:, None, None]
    j = np.arange(J + 1, dtype=float)[None, :, None]
    u = SUB[None, None, :]
    ages = j + u                                   # (1, J+1, 3)
    coh = t - j                                    # cohort quarter (n, J+1, 1)
    ev = spec.events
    fam = spec.family
    if fam == "P1v":
        S = survival(np.broadcast_to(ages, (n, J + 1, 3)), theta, fam,
                     cohort=np.broadcast_to(coh, (n, J + 1, 3)), c_mid=spec.c_mid)
    else:
        S = np.broadcast_to(survival(ages, theta, fam), (n, J + 1, 3))
    if ev.morat is not None:
        m0, m1 = ev.morat
        p = ev.pi if ev.pi is not None else pi
        ov = np.clip(np.minimum(t, m1) - np.maximum(t - ages, m0), 0.0, None)
        if np.any(ov > 0):
            cohb = np.broadcast_to(coh, ov.shape) if fam == "P1v" else None
            S_p = survival(ages - ov, theta, fam, cohort=cohb, c_mid=spec.c_mid)
            S = (1.0 - p) * S + p * S_p
    k = S.mean(axis=2)                              # (n, J+1)
    idx = (np.arange(1, n + 1)[:, None] - np.arange(J + 1)[None, :]) - (1 - J)
    A = (k * Dfull[idx]).sum(axis=1)
    if ev.acq is not None:
        ta, B = ev.acq
        kk = quarterly_kernel(theta, fam, 400, cohort=ta, c_mid=spec.c_mid)
        tail = np.cumsum(kk[::-1])[::-1] / kk.sum()  # sum_{j>=tau} k_j / sum k_j
        tau = np.arange(1, n + 1) - int(ta)
        ok = tau >= 0
        A[ok] += B * tail[np.minimum(tau[ok], len(tail) - 1)]
    return A


def carry(theta, D_hist, spec: Spec, h, g0=0.0, pi=None):
    """Book at T+1..T+h implied by loans already made (future disbursal set to zero)."""
    D = np.concatenate([np.asarray(D_hist, float), np.zeros(h)])
    return convolve(theta, D, spec, g0=g0, pi=pi)[len(D_hist):]


def remaining_term_profile(theta, D_hist, spec: Spec, g0=0.0, at=None):
    """Balance-weighted average remaining contractual term (quarters) of the book at
    quarter `at`, and share of the book falling due within 4/12/20 quarters
    (contractual schedule only, i.e. principal installments due, no prepayment)."""
    D_hist = np.asarray(D_hist, float)
    n = len(D_hist) if at is None else at
    J = spec.J
    Dfull = full_disbursal(D_hist, J, g0)
    num_rt, den = 0.0, 0.0
    due = {4: 0.0, 12: 0.0, 20: 0.0}
    for j in range(J + 1):
        c = n - j
        Dc = Dfull[c - (1 - J)]
        if Dc <= 0:
            continue
        for u in SUB:
            a = j + u
            s_now = survival([a], theta, spec.family, cohort=[c], c_mid=spec.c_mid)[0]
            if s_now <= 0:
                continue
            w = Dc * s_now / 3.0
            # contractual remaining term to final maturity, per tenor component
            if spec.family == "P2":
                T1, T2, ww, lam = theta
                comps = [(ww, T1), (1 - ww, T2)]
            else:
                comps = [(1.0, tenor_of(theta, spec.family, c, spec.c_mid))]
            # balance by component (schedule share) at age a
            bal = [(wt * max(0.0, 1 - a / T), T) for wt, T in comps]
            tot = sum(b for b, _ in bal)
            if tot <= 0:
                continue
            for b, T in bal:
                share = b / tot
                rem = max(T - a, 0.0)
                num_rt += w * share * rem
                for hq in due:
                    # straight-line: fraction of current principal due within hq quarters
                    due[hq] += w * share * (min(hq, rem) / rem if rem > 0 else 1.0)
            den += w
    return num_rt / den, {k: v / den for k, v in due.items()}
