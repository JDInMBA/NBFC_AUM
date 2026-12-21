"""Experiment 2, stage 1: simulate lenders and compute everything that does not need the
global ML models (kernel fits, benchmark forecasts, ML feature rows).

Sets (all with sigma_A = 1%, regimes balanced, half with vintage drift):
  train : 300 lenders, origins 12, 14, ..., 32 -> rows for the global ML models
  calib : 100 lenders, origins 24..32 step 2 -> design choices and conformal calibration
  test  : 200 lenders, origins 24..32 step 2 -> reported accuracy
Output: results/stage1.pkl
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from nbfc import forecast as F
from nbfc.estimate import fit_kernel
from nbfc.simulate import simulate_lender

OUT = os.environ.get("NBFC_RESULTS") or os.path.join(os.path.dirname(__file__), "..", "results")  # override: sensitivity runs only
REGIMES = ["smooth", "shock", "volatile"]
SETS = {"train": (300, 100_000), "calib": (100, 200_000), "test": (200, 300_000)}
EVAL_ORIGINS = [24, 26, 28, 30, 32]
TRAIN_ORIGINS = list(range(12, 33, 2))
FAMILIES = ("P1", "P2", "P1v")


def make_lender(setname, i):
    n, base = SETS[setname]
    rng = np.random.default_rng(base + i)
    regime = REGIMES[i % 3]
    drift = (i // 3) % 2 == 1
    return simulate_lender(rng, regime=regime, drift=drift, sigma_A=0.01)


def kfeatures(D_hist, A_hist, seed):
    f = fit_kernel(D_hist, A_hist, "P1", n_best=2, n_random=0, rng=np.random.default_rng(seed))
    return f, dict(carry=F.carry_ratios(f, D_hist, A_hist[-1]), life=f.life())


def rows_at_origin(D, A, T, kf, lender, setname):
    """ML rows at origin T. Targets are NaN beyond the end of the sample."""
    n = len(A)
    rowsA, rowsD = [], []
    for h in F.HORIZONS:
        if T + h > n:
            continue
        fut = D[T:T + F.H] if T + F.H <= n else np.concatenate([D[T:], np.zeros(T + F.H - n)])
        r = F.a_features(D, A, T, h, known_future=fut, kfeat=kf)
        r.update(lender=lender, set=setname, T=T, h=h, yA=np.log(A[T + h - 1] / A[T - 1]))
        rowsA.append(r)
    dbar = np.log(np.mean(D[T - 4:T]))
    for i in range(1, F.H + 1):
        if T + i > n:
            continue
        r = F.d_features(D, A, T, i)
        r.update(lender=lender, set=setname, T=T, yD=np.log(D[T + i - 1]) - dbar)
        rowsD.append(r)
    return rowsA, rowsD


def work(args):
    setname, i = args
    L = make_lender(setname, i)
    D, A = L.D, L.A
    lender = f"{setname}{i}"
    meta = dict(lender=lender, set=setname, regime=L.regime, drift=L.drift,
                life_true=L.life_true, book=L.params["book"], seas_amp=L.params["seas_amp"])
    rowsA, rowsD, origins = [], [], []
    orig_list = TRAIN_ORIGINS if setname == "train" else EVAL_ORIGINS
    for T in orig_list:
        Dh, Ah = D[:T], A[:T]
        f1, kf = kfeatures(Dh, Ah, seed=i * 100 + T)
        ra, rd = rows_at_origin(D, A, T, kf, lender, setname)
        rowsA += ra
        rowsD += rd
        if setname == "train":
            continue
        rec = dict(T=T, D_hist=Dh, A_hist=Ah, D_future=D[T:T + F.H], A_future=A[T:T + F.H],
                   scale=float(np.mean(np.abs(np.diff(Ah)))))
        fits = {"P1": f1}
        for fam in ("P2", "P1v"):
            fits[fam] = fit_kernel(Dh, Ah, fam, n_best=3, n_random=1,
                                   rng=np.random.default_rng(i * 100 + T + 7))
        # refit P1 with the full start set for forecasting (kfeature fit is a quick one)
        fits["P1"] = fit_kernel(Dh, Ah, "P1", n_best=3, n_random=1,
                                rng=np.random.default_rng(i * 100 + T + 3))
        rec["fits"] = fits
        dsn = F.d_seasonal_naive(Dh)
        rec["D_sn"] = dsn
        fc = {}
        fc["RW"] = F.f_rw(Ah)
        fc["Drift"] = F.f_drift(Ah)
        fc["ETS"] = F.f_ets(Ah)
        fc["ARIMA"] = F.f_arima(Ah)
        fc["ADL|SN"] = F.f_adl(Dh, Ah, dsn)
        fc["ADL|oracle"] = F.f_adl(Dh, Ah, rec["D_future"])
        rec["fc"] = fc
        # s_D: volatility of year-on-year log disbursal growth over the last 12 quarters
        lD = np.log(Dh)
        rec["sD"] = float(np.std(lD[-12:] - lD[-16:-4], ddof=1))
        origins.append(rec)
    return dict(meta=meta, rowsA=rowsA, rowsD=rowsD, origins=origins)


def main():
    jobs = [(s, i) for s, (n, _) in SETS.items() for i in range(n)]
    t0 = time.time()
    with Pool(4) as p:
        res = p.map(work, jobs, chunksize=2)
    print(f"stage1 done in {time.time() - t0:.0f}s")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "stage1.pkl"), "wb") as fh:
        pickle.dump(res, fh)


if __name__ == "__main__":
    main()
