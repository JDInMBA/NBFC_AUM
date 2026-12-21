"""Experiment 3: the two real lenders.

  fit   : full-sample kernel families, BIC choice, block bootstrap, maturity validation,
          carry (locked-in book) profile and required-disbursal inversion
  fc    : rolling-origin forecasts (origins Q4 FY22 .. Q4 FY26) with the simulation-trained
          global models and kernel fits that include the known events
Outputs results/real_*.csv / .json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from nbfc import forecast as F
from nbfc.estimate import block_bootstrap, fit_kernel
from nbfc.kernel import carry, convolve, mean_age, remaining_term_profile
from nbfc.realdata import load
from run_forecast_stage1 import rows_at_origin
from run_forecast_stage2 import CS, robust_sd, select_fit

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FAMS = ("P1", "P2", "P1v")
CAGL_DISCLOSED = {2: 15.0, 3: 13.0, 4: 16.0, 25: 18.4, 33: 20.4}   # months, avg maturity of assets
# 33 = Q1 FY2027: 20.4 per the Q1 FY27 investor presentation, p. 43 (20.5 is the Q4 FY2026 figure)
CHOLA_ALM = {4: 33.7, 12: 71.7, 20: 85.3}                            # % due within 1/3/5 years, 30 Jun 2026


def full_fits(v):
    return {f: fit_kernel(v["D"], v["A"], f, events=v["events"], n_best=6, n_random=4,
                          rng=np.random.default_rng(11)) for f in FAMS}


def _boot(args):
    key, fam, seed, nb = args
    v = load()[key]
    fit = full_fits(v)[fam]
    n = len(v["A"])
    return block_bootstrap(fit, v["D"], n_boot=nb, block=4, seed=seed, life_cohorts=[1, n])


def do_fit():
    data = load()
    rows, boot_out, valid, carry_rows, inv = [], {}, [], [], []
    sel = {}
    for key, v in data.items():
        n = len(v["A"])
        fits = full_fits(v)
        for fam, f in fits.items():
            rows.append(dict(lender=key, family=fam, theta=np.round(f.theta, 4).tolist(),
                             g0=f.g0, pi=f.pi, rmse_pct=100 * f.rmse, bic=f.bic,
                             life_first=f.life(1), life_mid=f.life(), life_last=f.life(n),
                             T_first_m=3 * (f.theta[0] * np.exp(f.theta[1] * (1 - f.spec.c_mid)) if fam == "P1v" else max(f.theta[0], f.theta[1] if fam == "P2" else 0)),
                             T_last_m=3 * (f.theta[0] * np.exp(f.theta[1] * (n - f.spec.c_mid)) if fam == "P1v" else max(f.theta[0], f.theta[1] if fam == "P2" else 0))))
        best = min(fits.values(), key=lambda f: f.bic)
        sel[key] = best
        # validation against the lenders' own maturity disclosures (not used in estimation)
        if key == "CAGL":
            for t, disc in CAGL_DISCLOSED.items():
                rt, _ = remaining_term_profile(best.theta, v["D"][:t], best.spec, g0=best.g0, at=t)
                valid.append(dict(lender=key, measure="average remaining term (months)",
                                  quarter=v["quarters"][t - 1], model=3 * rt, disclosed=disc))
        else:
            for fam in ("P1", "P2"):
                f = fits[fam]
                _, due = remaining_term_profile(f.theta, v["D"], f.spec, g0=f.g0, at=n)
                for hq, disc in CHOLA_ALM.items():
                    valid.append(dict(lender=key, measure=f"share due within {hq // 4} year(s) [{fam}]",
                                      quarter=v["quarters"][-1], model=100 * due[hq], disclosed=disc))
        # carry profile at the last quarter: share of the book in h quarters locked in today
        c = carry(best.theta, v["D"], best.spec, 8, g0=best.g0, pi=best.pi) * np.exp(best.resid[-1])
        for h in range(1, 9):
            carry_rows.append(dict(lender=key, h=h, carry_share_of_current=c[h - 1] / v["A"][-1]))
        # required disbursal: flat quarterly disbursal that delivers a target 4-quarter growth
        for g in (0.10, 0.15, 0.20, 0.25):
            target = v["A"][-1] * (1 + g)
            k_new = convolve(best.theta, np.concatenate([v["D"], np.ones(4)]), best.spec, g0=best.g0,
                             pi=best.pi)[-1] - convolve(best.theta, np.concatenate([v["D"], np.zeros(4)]),
                                                         best.spec, g0=best.g0, pi=best.pi)[-1]
            # the forecast book is (carry + new) * exp(last residual), as in the hybrid forecast;
            # c already carries that factor, so the new-lending part must carry it too
            req = (target - c[3]) / (k_new * np.exp(best.resid[-1]))
            life = best.life(n)
            inv.append(dict(lender=key, growth=g, required_quarterly=req,
                            last4_mean=float(np.mean(v["D"][-4:])),
                            naive_req_life=target / life,
                            naive_req_ratio=target / (v["A"][-1] / np.mean(v["D"][-4:]))))
        # shortcut vs structural life
        g4 = (v["D"][-4:].sum() / v["D"][-8:-4].sum()) ** 0.25 - 1
        boot_out[key + "_shortcut"] = dict(shortcut=float(v["A"][-1] / np.mean(v["D"][-4:])),
                                           life_last=best.life(n), mean_age=mean_age(best.theta, best.family, n, best.spec.c_mid),
                                           g_trail=g4, family=best.family)
    # bootstrap of the selected model (parallel over 4 chunks of 50)
    jobs = [(key, sel[key].family, 100 + s, 50) for key in data for s in range(4)]
    with Pool(4) as p:
        outs = p.map(_boot, jobs)
    for key in data:
        draws = [d for (k, *_), o in zip(jobs, outs) if k == key for d in o]
        lf = np.array([d["life"] for d in draws])
        th = np.array([d["theta"] for d in draws])
        rec = dict(family=sel[key].family, n=len(draws),
                   life_first_ci=np.percentile(lf[:, 0], [5, 95]).tolist(),
                   life_last_ci=np.percentile(lf[:, 1], [5, 95]).tolist())
        if sel[key].family == "P1v":
            rec["b_ci"] = np.percentile(th[:, 1], [5, 95]).tolist()
            rec["b_pos_share"] = float((th[:, 1] > 0).mean())
            n = len(data[key]["A"])
            T1 = th[:, 0] * np.exp(th[:, 1] * (1 - sel[key].spec.c_mid))
            Tn = th[:, 0] * np.exp(th[:, 1] * (n - sel[key].spec.c_mid))
            rec["tenor_first_m_ci"] = (3 * np.percentile(np.clip(T1, 1, 80), [5, 95])).tolist()
            rec["tenor_last_m_ci"] = (3 * np.percentile(np.clip(Tn, 1, 80), [5, 95])).tolist()
        boot_out[key] = rec
    pd.DataFrame(rows).to_csv(os.path.join(RES, "real_fits.csv"), index=False)
    pd.DataFrame(valid).to_csv(os.path.join(RES, "real_validation.csv"), index=False)
    pd.DataFrame(carry_rows).to_csv(os.path.join(RES, "real_carry.csv"), index=False)
    pd.DataFrame(inv).to_csv(os.path.join(RES, "real_inversion.csv"), index=False)
    with open(os.path.join(RES, "real_bootstrap.json"), "w") as fh:
        json.dump(boot_out, fh, indent=1, default=float)
    # fitted paths for the figure
    fp = []
    for key, v in data.items():
        for t, (a, fv) in enumerate(zip(v["A"], sel[key].fitted), start=1):
            fp.append(dict(lender=key, t=t, quarter=v["quarters"][t - 1], A=a, fitted=fv, D=v["D"][t - 1]))
    pd.DataFrame(fp).to_csv(os.path.join(RES, "real_fitted.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(valid).round(1).to_string())
    print(pd.DataFrame(carry_rows).round(3).to_string())
    print(pd.DataFrame(inv).round(0).to_string())
    print(json.dumps(boot_out, indent=1, default=float))


def _origin(args):
    key, T = args
    v = load()[key]
    D, A, ev = v["D"], v["A"], v["events"]
    Dh, Ah = D[:T], A[:T]
    fits = {f: fit_kernel(Dh, Ah, f, events=ev, n_best=4, n_random=2,
                          rng=np.random.default_rng(1000 + T)) for f in FAMS}
    kf = dict(carry=F.carry_ratios(fits["P1"], Dh, Ah[-1]), life=fits["P1"].life())
    ra, rd = rows_at_origin(D, A, T, kf, key, "real")
    fc = dict(RW=F.f_rw(Ah), Drift=F.f_drift(Ah), ETS=F.f_ets(Ah), ARIMA=F.f_arima(Ah))
    fut = D[T:T + 4]
    if len(fut) < 4:
        fut = np.concatenate([fut, np.full(4 - len(fut), np.nan)])
    dsn = F.d_seasonal_naive(Dh)
    fc["ADL|SN"] = F.f_adl(Dh, Ah, dsn)
    fc["ADL|oracle"] = F.f_adl(Dh, Ah, np.nan_to_num(fut, nan=fut[~np.isnan(fut)][-1]))
    lD = np.log(Dh)
    return dict(key=key, T=T, D_hist=Dh, A_hist=Ah, D_future=np.nan_to_num(fut, nan=fut[~np.isnan(fut)][-1]),
                A_future=np.concatenate([A[T:T + 4], np.full(max(0, T + 4 - len(A)), np.nan)]),
                scale=float(np.mean(np.abs(np.diff(Ah)))), fits=fits, D_sn=dsn, fc=fc,
                sD=float(np.std(lD[-12:] - lD[-16:-4], ddof=1)), rowsA=ra, rowsD=rd)


def forecast_records(recs, models, n=33):
    """All method forecasts at the given origins, scored where the sample (length n) has the
    outcome. Shared by do_fc (origins 16..32) and run_postsample.py (origin 33, n = 34).
    Returns the records and the GBM-D disbursal forecasts by (lender, origin)."""
    from run_forecast_stage2 import origin_forecasts
    records, dfc = [], {}
    for rec in recs:
        T = rec["T"]
        Dh, Ah = rec["D_hist"], rec["A_hist"]
        dbar = np.log(np.mean(Dh[-4:]))
        # GBM-D needs rows for i = 1..4 even past the sample end: build them directly
        rd = pd.DataFrame([dict(F.d_features(np.concatenate([Dh, np.ones(4)]), np.concatenate([Ah, np.ones(4)]), T, i)) for i in range(1, 5)]).assign(key=0)
        Dgbm = np.exp(models["GBM-D"].predict(rd, "key") + dbar)
        dfc[(rec["key"], T)] = Dgbm
        ea = pd.DataFrame(rec["rowsA"])
        if len(ea) == 0:
            continue
        predA = {}
        for name in ["GBM-A", "GBM-A_c", "MLP-A", "MLP-A_c", "GBM-AK", "GBM-AK_c"]:
            predA[name] = dict(zip(ea.h, models[name].predict(ea.reset_index(drop=True), "h")))
        ea2 = ea.copy()
        for i in range(1, 5):
            ea2[f"fD{i}"] = np.where(ea2.h >= i, Dgbm[i - 1] / Ah[-1], 0.0)
        predA["GBM-A_c|GBM-D"] = dict(zip(ea2.h, models["GBM-A_c"].predict(ea2.reset_index(drop=True), "h")))
        out, kern = origin_forecasts(rec, predA, Dgbm)
        for (m, setting), arr in out.items():
            for h in F.HORIZONS:
                if T + h > n or np.isnan(arr[h - 1]):
                    continue
                row = dict(lender=rec["key"], T=T, h=h, method=m, setting=setting, fc=float(arr[h - 1]),
                           actual=float(rec["A_future"][h - 1]), scale=rec["scale"], sD=rec["sD"], sDr=robust_sd(rec["D_hist"]))
                for csn in CS:
                    row[f"cshare_{csn}"] = float(kern[csn]["carry_share"][h - 1])
                    row[f"s0_{csn}"] = kern[csn]["s0"]
                    row[f"fam_{csn}"] = kern[csn]["family"]
                records.append(row)
    return records, dfc


def do_fc():
    with open(os.path.join(RES, "models.pkl"), "rb") as fh:
        models = pickle.load(fh)
    jobs = [(k, T) for k in ("CAGL", "Chola") for T in range(16, 33)]
    with Pool(4) as p:
        recs = p.map(_origin, jobs)
    with open(os.path.join(RES, "real_origins.pkl"), "wb") as fh:
        pickle.dump(recs, fh)
    records, _ = forecast_records(recs, models, n=33)
    df = pd.DataFrame(records)
    df["ape"] = 100 * np.abs(df.fc / df.actual - 1)
    df["ase"] = np.abs(df.fc - df.actual) / df.scale
    df["le"] = np.log(df.actual / df.fc)
    df.to_csv(os.path.join(RES, "real_forecasts.csv"), index=False)
    print("real records", len(df))


if __name__ == "__main__":
    {"fit": do_fit, "fc": do_fc}[sys.argv[1]]()
