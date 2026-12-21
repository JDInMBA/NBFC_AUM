"""Experiment 1: can portfolio life be recovered from 36 quarters of disbursal and book?

600 synthetic lenders without vintage drift: 3 disbursal regimes x 2 reporting-noise levels
x 100 lenders. Estimators: P1 kernel, BIC choice among P1/P2, the AUM-to-disbursal
shortcut (current-quarter and four-quarter versions), and a non-parametric monotone kernel
(NNLS with a second-difference penalty) given the full disbursal history.
Output: results/exp1_identification.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(__file__))
from nbfc.estimate import fit_kernel
from nbfc.kernel import quarterly_kernel
from nbfc.simulate import N_OBS, N_PRE, simulate_lender

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
J_NP, MU = 40, 0.3


def nnls_kernel(D_all, A, J=J_NP, mu=MU):
    """k_j = sum_{i>=j} delta_i, delta >= 0, relative-error weights, smoothness penalty."""
    n = len(A)
    off = len(D_all) - n
    cs = np.zeros((n, J + 1))
    for t in range(n):
        lags = D_all[off + t - np.arange(J + 1)]
        cs[t] = np.cumsum(lags)              # Z[t, i] = sum_{j<=i} D_{t-j}
    Z = cs / A[:, None]
    U = np.triu(np.ones((J + 1, J + 1)))     # k = U delta
    D2 = np.diff(np.eye(J + 1), 2, axis=0) @ U
    M = np.vstack([Z, np.sqrt(mu) * D2])
    b = np.concatenate([np.ones(n), np.zeros(D2.shape[0])])
    delta, _ = nnls(M, b, maxiter=5000)
    return U @ delta


def one(args):
    i, regime, sig = args
    rng = np.random.default_rng(10_000 + i)
    L = simulate_lender(rng, regime=regime, drift=False, sigma_A=sig)
    k_true = L.k_true
    out = dict(id=i, regime=regime, sigma_A=sig, life_true=L.life_true, mbar=L.mean_age_true,
               book=L.params["book"])
    f1 = fit_kernel(L.D, L.A, "P1", rng=np.random.default_rng(i))
    f2 = fit_kernel(L.D, L.A, "P2", rng=np.random.default_rng(i))
    out["life_P1"] = f1.life()
    out["life_BIC"] = (f1 if f1.bic <= f2.bic else f2).life()
    out["bic_pick"] = "P1" if f1.bic <= f2.bic else "P2"
    out["T_P1"], out["lam_P1"] = f1.theta
    out["kerr_P1"] = float(np.sqrt(np.mean((quarterly_kernel(f1.theta, "P1", 19) - k_true[:20]) ** 2)))
    out["short_cur"] = L.A[-1] / L.D[-1]
    out["short_4q"] = L.A[-1] / L.D[-4:].mean()
    g4 = (L.D[-4:].sum() / L.D[-8:-4].sum()) ** 0.25 - 1
    out["g_trail"] = g4
    out["prop2_pred"] = -g4 * (L.mean_age_true - 1.5)
    knp = nnls_kernel(L.D_all, L.A)
    out["life_NP"] = knp.sum()
    out["kerr_NP"] = float(np.sqrt(np.mean((knp[:20] - k_true[:20]) ** 2)))
    return out


def main():
    jobs = []
    i = 0
    for regime in ["smooth", "shock", "volatile"]:
        for sig in [0.005, 0.02]:
            for _ in range(100):
                jobs.append((i, regime, sig))
                i += 1
    with Pool(4) as p:
        rows = p.map(one, jobs, chunksize=4)
    df = pd.DataFrame(rows)
    for c in ["life_P1", "life_BIC", "short_cur", "short_4q", "life_NP"]:
        df["err_" + c] = 100 * (df[c] / df["life_true"] - 1)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "exp1_identification.csv"), index=False)
    g = df.groupby(["regime", "sigma_A"])
    tab = pd.DataFrame({
        "P1 MAE": g["err_life_P1"].apply(lambda x: x.abs().mean()),
        "P1 bias": g["err_life_P1"].mean(),
        "BIC MAE": g["err_life_BIC"].apply(lambda x: x.abs().mean()),
        "Short4q MAE": g["err_short_4q"].apply(lambda x: x.abs().mean()),
        "Short4q bias": g["err_short_4q"].mean(),
        "ShortCur MAE": g["err_short_cur"].apply(lambda x: x.abs().mean()),
        "NP MAE": g["err_life_NP"].apply(lambda x: x.abs().mean()),
        "kerr P1": g["kerr_P1"].median(),
        "kerr NP": g["kerr_NP"].median(),
    })
    print(tab.round(2))
    print("corr(prop2_pred, short_4q error):",
          np.corrcoef(df.prop2_pred, df.err_short_4q / 100)[0, 1].round(3))


if __name__ == "__main__":
    main()
