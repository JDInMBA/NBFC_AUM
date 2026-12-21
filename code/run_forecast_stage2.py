"""Experiment 2, stage 2: train global ML models, build all forecasts, evaluate point
accuracy and conformal prediction intervals.

Outputs
  results/exp2_forecasts.csv  one row per (lender, origin, horizon, method)
  results/exp2_intervals.csv  coverage / width / interval score by method, horizon, regime
  results/models.pkl          trained global models (reused for the real lenders)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from nbfc import forecast as F
from nbfc.kernel import carry
from nbfc.ml import GlobalModel

RES = os.environ.get("NBFC_RESULTS") or os.path.join(os.path.dirname(__file__), "..", "results")  # override: sensitivity runs only
CS = {"CS1": ("P1", "P1v"), "CS2": ("P1", "P2", "P1v")}
FD = [f"fD{i}" for i in range(1, 5)]
KF = [f"carry{i}" for i in range(1, 5)] + ["kz"]


def robust_sd(D_hist, window=16):
    """Robust (MAD-based) volatility of year-on-year log disbursal growth, last `window` quarters.
    Unlike the standard deviation it is not dominated by a single collapse in lending."""
    lD = np.log(np.asarray(D_hist, float))
    w = min(window, len(lD) - 4)
    d4 = lD[-w:] - lD[-w - 4:-4]
    return float(1.4826 * np.median(np.abs(d4 - np.median(d4))))


def train_models(trA, trD, seed=0):
    m = {}
    m["GBM-A"] = GlobalModel("gbm", seed, drop=FD + KF).fit(trA, "h", "yA")
    m["GBM-A_c"] = GlobalModel("gbm", seed, drop=KF).fit(trA, "h", "yA")
    m["MLP-A"] = GlobalModel("mlp", seed, drop=FD + KF).fit(trA, "h", "yA")
    m["MLP-A_c"] = GlobalModel("mlp", seed, drop=KF).fit(trA, "h", "yA")
    m["GBM-AK"] = GlobalModel("gbm", seed, drop=FD).fit(trA, "h", "yA")
    m["GBM-AK_c"] = GlobalModel("gbm", seed).fit(trA, "h", "yA")
    trD = trD.assign(key=0)
    m["GBM-D"] = GlobalModel("gbm", seed).fit(trD, "key", "yD")
    return m


def select_fit(fits, families):
    return min((fits[f] for f in families), key=lambda f: f.bic)


def origin_forecasts(rec, predA, Dgbm, Dets=None):
    """All forecasts at one origin. predA: dict method -> {h: log growth}."""
    Dh, Ah = rec["D_hist"], rec["A_hist"]
    Dets = F.d_ets(Dh) if Dets is None else Dets
    AT = Ah[-1]
    out = {}   # (method, setting) -> array over h=1..4 (nan where unavailable)
    for k, v in rec["fc"].items():
        if k == "ADL|oracle":
            out[("ADL", "known")] = v
        elif k == "ADL|SN":
            out[("ADL|SN", "forecast")] = v
        else:
            out[(k, "forecast")] = v
            out[(k, "known")] = v      # univariate: identical in both settings
    out[("ADL|GBM-D", "forecast")] = F.f_adl(Dh, Ah, Dgbm)
    for name, setting in [("GBM-A", "forecast"), ("MLP-A", "forecast"), ("GBM-AK", "forecast"),
                          ("GBM-A_c", "known"), ("MLP-A_c", "known"), ("GBM-AK_c", "known"),
                          ("GBM-A_c|GBM-D", "forecast")]:
        arr = np.full(4, np.nan)
        for h, g in predA[name].items():
            arr[h - 1] = AT * np.exp(g)
        out[(name.replace("_c", ""), setting)] = arr
    kern = {}
    for csn, fams in CS.items():
        fit = select_fit(rec["fits"], fams)
        for dname, Dfut, setting in [("SN", rec["D_sn"], "forecast"), ("ETS-D", Dets, "forecast"),
                                     ("GBM-D", Dgbm, "forecast"), ("oracle", rec["D_future"], "known")]:
            s = F.structural_forecast(fit, Dh, Dfut)
            hy = F.hybrid_forecast(fit, Dh, Dfut)
            suf = "" if dname == "oracle" else f"|{dname}"
            out[(f"K{suf}[{csn}]", setting)] = s
            out[(f"H{suf}[{csn}]", setting)] = hy
        c = carry(fit.theta, Dh, fit.spec, 4, g0=fit.g0, pi=fit.pi) * np.exp(fit.resid[-1])
        hy = out[(f"H|GBM-D[{csn}]", "forecast")]
        kern[csn] = dict(carry_share=c / hy, s0=fit.rmse, family=fit.family)
    add_combos(out)
    return out, kern


def _gm(a, b):
    return np.exp(0.5 * np.log(a) + 0.5 * np.log(b))


def add_combos(out):
    """Equal-weight geometric-mean combinations. The kernel combinations are the methods under
    test; the non-kernel pairs are controls showing how much any combination of two
    different forecasters gains."""
    for csn in CS:
        out[(f"Combo[{csn}]", "forecast")] = _gm(out[(f"H|GBM-D[{csn}]", "forecast")], out[("GBM-AK", "forecast")])
        out[(f"Combo-A[{csn}]", "forecast")] = _gm(out[(f"H|GBM-D[{csn}]", "forecast")], out[("GBM-A", "forecast")])
    out[("Ctrl GBM-A+ARIMA", "forecast")] = _gm(out[("GBM-A", "forecast")], out[("ARIMA", "forecast")])
    out[("Ctrl GBM-A+MLP-A", "forecast")] = _gm(out[("GBM-A", "forecast")], out[("MLP-A", "forecast")])
    out[("Ctrl GBM-A+ADL|GBM-D", "forecast")] = _gm(out[("GBM-A", "forecast")], out[("ADL|GBM-D", "forecast")])
    out[("Ctrl GBM-A+GBM-A|GBM-D", "forecast")] = _gm(out[("GBM-A", "forecast")], out[("GBM-A|GBM-D", "forecast")])


def main(seed=0):
    with open(os.path.join(RES, "stage1.pkl"), "rb") as fh:
        res = pickle.load(fh)
    ets_path = os.path.join(RES, "ets_d_cache.pkl")
    ets_cache = pickle.load(open(ets_path, "rb")) if os.path.exists(ets_path) else {}
    meta = pd.DataFrame([r["meta"] for r in res]).set_index("lender")
    rowsA = pd.DataFrame([x for r in res for x in r["rowsA"]])
    rowsD = pd.DataFrame([x for r in res for x in r["rowsD"]])
    trA, trD = rowsA[rowsA.set == "train"], rowsD[rowsD.set == "train"]
    print("training rows: A", len(trA), "D", len(trD))
    models = train_models(trA, trD, seed=seed)
    if seed == 0:
        with open(os.path.join(RES, "models.pkl"), "wb") as fh:
            pickle.dump(models, fh)

    evA = rowsA[rowsA.set != "train"].reset_index(drop=True)
    evD = rowsD[rowsD.set != "train"].reset_index(drop=True).assign(key=0)
    evD["pred"] = models["GBM-D"].predict(evD, "key")
    preds = {}
    for name in ["GBM-A", "GBM-A_c", "MLP-A", "MLP-A_c", "GBM-AK", "GBM-AK_c"]:
        evA[name] = models[name].predict(evA, "h")

    records = []
    for r in res:
        if r["meta"]["set"] == "train":
            continue
        lender = r["meta"]["lender"]
        for rec in r["origins"]:
            T = rec["T"]
            Dh = rec["D_hist"]
            dbar = np.log(np.mean(Dh[-4:]))
            dd = evD[(evD.lender == lender) & (evD["T"] == T)].sort_values("h")
            # GBM-D predictions exist for i = 1..min(4, 36-T); extend if needed (not needed here)
            Dgbm = np.exp(dd["pred"].to_numpy() + dbar)
            if len(Dgbm) < 4:
                Dgbm = np.concatenate([Dgbm, np.repeat(Dgbm[-1], 4 - len(Dgbm))])
            ea = evA[(evA.lender == lender) & (evA["T"] == T)]
            predA = {n: dict(zip(ea.h, ea[n])) for n in ["GBM-A", "GBM-A_c", "MLP-A", "MLP-A_c",
                                                           "GBM-AK", "GBM-AK_c"]}
            # two-stage without the kernel: conditional GBM fed the GBM-D disbursal path
            ea2 = ea.copy()
            for i in range(1, 5):
                ea2[f"fD{i}"] = np.where(ea2.h >= i, Dgbm[i - 1] / rec["A_hist"][-1], 0.0)
            predA["GBM-A_c|GBM-D"] = dict(zip(ea2.h, models["GBM-A_c"].predict(ea2.reset_index(drop=True), "h")))
            key = (lender, T)
            if key not in ets_cache:
                ets_cache[key] = F.d_ets(Dh)
            out, kern = origin_forecasts(rec, predA, Dgbm, ets_cache[key])
            for (m, setting), arr in out.items():
                for h in F.HORIZONS:
                    if T + h > 36 or np.isnan(arr[h - 1]):
                        continue
                    a = rec["A_future"][h - 1]
                    row = dict(lender=lender, set=r["meta"]["set"], regime=r["meta"]["regime"],
                               drift=r["meta"]["drift"], T=T, h=h, method=m, setting=setting,
                               fc=float(arr[h - 1]), actual=float(a), scale=rec["scale"],
                               sD=rec["sD"], sDr=robust_sd(rec["D_hist"]))
                    for csn in CS:
                        row[f"cshare_{csn}"] = float(kern[csn]["carry_share"][h - 1])
                        row[f"s0_{csn}"] = kern[csn]["s0"]
                        row[f"fam_{csn}"] = kern[csn]["family"]
                    records.append(row)
    df = pd.DataFrame(records)
    df["ape"] = 100 * np.abs(df.fc / df.actual - 1)
    df["ase"] = np.abs(df.fc - df.actual) / df.scale
    df["le"] = np.log(df.actual / df.fc)
    pickle.dump(ets_cache, open(ets_path, "wb"))
    name = "exp2_forecasts.csv" if seed == 0 else f"exp2_forecasts_seed{seed}.csv"
    df.to_csv(os.path.join(RES, name), index=False)
    print("records:", len(df))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
