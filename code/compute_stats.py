"""Statistics and tables for Experiments 1-3 (every number quoted in the text).

Writes results/tables/*.csv and results/intext_stats.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))
RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)
S = {}

# --------------------------------------------------------------------------- Exp 1
e1 = pd.read_csv(os.path.join(RES, "exp1_identification.csv"))
g = e1.groupby(["regime", "sigma_A"])
t1 = pd.DataFrame({
    "Structural P1 MAE": g.err_life_P1.apply(lambda x: x.abs().mean()),
    "Structural P1 bias": g.err_life_P1.mean(),
    "BIC(P1,P2) MAE": g.err_life_BIC.apply(lambda x: x.abs().mean()),
    "Shortcut 4q MAE": g.err_short_4q.apply(lambda x: x.abs().mean()),
    "Shortcut 4q bias": g.err_short_4q.mean(),
    "Shortcut 1q MAE": g.err_short_cur.apply(lambda x: x.abs().mean()),
    "Non-param. MAE": g.err_life_NP.apply(lambda x: x.abs().mean()),
    "Kernel RMSE P1": g.kerr_P1.median(),
    "Kernel RMSE NP": g.kerr_NP.median(),
}).reset_index()
order = {"smooth": 0, "shock": 1, "volatile": 2}
t1 = t1.sort_values(["regime", "sigma_A"], key=lambda s: s.map(order) if s.name == "regime" else s)
t1.to_csv(os.path.join(TAB, "table_exp1.csv"), index=False)
S["exp1"] = dict(
    p1_mae_range=[t1["Structural P1 MAE"].min(), t1["Structural P1 MAE"].max()],
    short_mae_range=[t1["Shortcut 4q MAE"].min(), t1["Shortcut 4q MAE"].max()],
    ratio_range=[(t1["Shortcut 4q MAE"] / t1["Structural P1 MAE"]).min(),
                 (t1["Shortcut 4q MAE"] / t1["Structural P1 MAE"]).max()],
    overall_ratio=e1.err_short_4q.abs().mean() / e1.err_life_P1.abs().mean(),
    prop2_corr=float(np.corrcoef(e1.prop2_pred, e1.err_short_4q / 100)[0, 1]),
    prop2_slope=float(np.polyfit(e1.prop2_pred, e1.err_short_4q / 100, 1)[0]),
    short_overstate_share=float((e1.err_short_4q > 0).mean()),
    bic_p2_share=float((e1.bic_pick == "P2").mean()),
    p1_mae_by_book=e1.groupby("book").err_life_P1.apply(lambda x: x.abs().mean()).to_dict(),
    short_mae_by_book=e1.groupby("book").err_short_4q.apply(lambda x: x.abs().mean()).to_dict(),
)

# --------------------------------------------------------------------------- Exp 2
f = pd.read_csv(os.path.join(RES, "exp2_forecasts.csv"))
cal, test = f[f.set == "calib"], f[f.set == "test"]

# design choice on calibration lenders: candidate kernel set
cs_score = {cs: cal[(cal.method == f"K[{cs}]") & (cal.setting == "known")].ape.mean() for cs in ("CS1", "CS2")}
CS = min(cs_score, key=cs_score.get)
S["exp2_cs_choice"] = dict(chosen=CS, calib_mape=cs_score)


def rename(df):
    df = df[~df.method.str.contains(r"\[") | df.method.str.contains(rf"\[{CS}\]")].copy()
    df["method"] = df.method.str.replace(rf"\[{CS}\]", "", regex=True)
    return df


cal, test = rename(cal), rename(test)
NAMES = {"H|GBM-D": "Kernel-ML hybrid (K+GBM-D+AR)", "K|GBM-D": "Kernel-ML (K+GBM-D)",
         "H|SN": "Kernel hybrid, seasonal-naive D", "K|SN": "Kernel, seasonal-naive D",
         "Combo": "Combination (Kernel-ML hybrid & GBM-AK)", "GBM-AK": "GBM-A + kernel features",
         "GBM-A": "GBM on AUM", "MLP-A": "MLP on AUM", "GBM-A|GBM-D": "GBM on AUM fed GBM-D",
         "ADL|GBM-D": "ADL fed GBM-D", "ADL|SN": "ADL, seasonal-naive D", "ARIMA": "ARIMA",
         "ETS": "ETS (damped)", "Drift": "Drift", "RW": "Random walk",
         "H": "Kernel hybrid (K+AR)", "K": "Kernel (structural)", "ADL": "ADL"}


def lender_mean(df, metric="ape"):
    return df.groupby(["setting", "method", "h", "lender"])[metric].mean().reset_index()


def acc_table(df):
    lm = lender_mean(df)
    la = lender_mean(df, "ase")
    tab = lm.groupby(["setting", "method", "h"]).ape.mean().unstack("h")
    tab.columns = [f"MAPE h={h}" for h in tab.columns]
    tab["MASE h=4"] = la[la.h == 4].groupby(["setting", "method"]).ase.mean()
    return tab.reset_index()


t2 = acc_table(test)
t2["name"] = t2.method.map(NAMES).fillna(t2.method)
t2 = t2.sort_values(["setting", "MAPE h=4"])
t2.to_csv(os.path.join(TAB, "table_exp2_accuracy.csv"), index=False)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


tests = []
for setting in ("known", "forecast"):
    lm = lender_mean(test[test.setting == setting])
    for h in (1, 2, 4):
        piv = lm[lm.h == h].pivot(index="lender", columns="method", values="ape")
        best = piv.mean().idxmin()
        others = [m for m in piv.columns if m != best]
        ps, wins, rel = [], [], []
        for m in others:
            d = piv[best] - piv[m]
            ps.append(wilcoxon(piv[best], piv[m]).pvalue)
            wins.append(float((d < 0).mean()))
            rel.append(float(1 - piv[best].mean() / piv[m].mean()))
        for m, p, pa, w, r in zip(others, ps, holm(ps), wins, rel):
            tests.append(dict(setting=setting, h=h, best=best, other=m, p=p, p_holm=pa,
                              best_win_rate=w, rel_reduction=r))
tt = pd.DataFrame(tests)
tt.to_csv(os.path.join(TAB, "table_exp2_tests.csv"), index=False)

# key pairwise comparisons (pre-specified)
PAIRS = [("forecast", "H|GBM-D", "GBM-A"), ("forecast", "H|GBM-D", "GBM-AK"),
         ("forecast", "H|GBM-D", "H|SN"), ("forecast", "H|GBM-D", "ADL|GBM-D"),
         ("forecast", "H|GBM-D", "GBM-A|GBM-D"), ("forecast", "Combo", "H|GBM-D"),
         ("forecast", "Combo", "GBM-AK"), ("forecast", "Combo", "GBM-A"), ("forecast", "GBM-AK", "GBM-A"),
         ("forecast", "H|GBM-D", "ARIMA"), ("forecast", "H|GBM-D", "H|ETS-D"), ("forecast", "H|ETS-D", "H|SN"),
         ("forecast", "Combo", "Ctrl GBM-A+ARIMA"), ("forecast", "Combo", "Ctrl GBM-A+GBM-A|GBM-D"),
         ("known", "H", "ADL"), ("known", "H", "GBM-A"), ("known", "H", "GBM-AK"), ("known", "H", "K")]
pr = []
for setting, a, b in PAIRS:
    lm = lender_mean(test[test.setting == setting])
    for h in (1, 2, 4):
        piv = lm[lm.h == h].pivot(index="lender", columns="method", values="ape")
        if a not in piv or b not in piv:
            continue
        pr.append(dict(setting=setting, a=a, b=b, h=h, mape_a=piv[a].mean(), mape_b=piv[b].mean(),
                       rel_reduction=1 - piv[a].mean() / piv[b].mean(),
                       win_rate=float((piv[a] < piv[b]).mean()),
                       p=wilcoxon(piv[a], piv[b]).pvalue))
pr = pd.DataFrame(pr)
pr["p_holm"] = holm(pr.p.values)
pr.to_csv(os.path.join(TAB, "table_exp2_pairs.csv"), index=False)

# by regime and drift (unconditional, h=4)
lm = test[test.setting == "forecast"].groupby(["regime", "method", "h", "lender"]).ape.mean().reset_index()
reg = lm.groupby(["regime", "method", "h"]).ape.mean().unstack(["regime"]).reset_index()
reg.to_csv(os.path.join(TAB, "table_exp2_regime.csv"), index=False)
lmd = test.groupby(["drift", "setting", "method", "h", "lender"]).ape.mean().reset_index()
drf = lmd.groupby(["drift", "setting", "method", "h"]).ape.mean().unstack("drift").reset_index()
drf.to_csv(os.path.join(TAB, "table_exp2_drift.csv"), index=False)
# BIC family choice
fams = test[(test.method == "K") & (test.h == 1)].drop_duplicates(["lender", "T"])
S["exp2_family_choice"] = fams.groupby("drift")[f"fam_{CS}"].value_counts(normalize=True).round(3).to_dict()
S["exp2_family_choice"] = {str(k): v for k, v in S["exp2_family_choice"].items()}

# carry share and the gap between two-stage and AUM-only ML
x = test[(test.setting == "forecast") & (test.method.isin(["H|GBM-D", "GBM-A", "GBM-AK", "ARIMA"]))]
x = x.groupby(["lender", "h", "method"]).agg(ape=("ape", "mean"), cs=(f"cshare_{CS}", "mean")).reset_index()
piv = x.pivot_table(index=["lender", "h"], columns="method", values="ape").reset_index()
csm = x.groupby(["lender", "h"]).cs.mean().reset_index()
piv = piv.merge(csm, on=["lender", "h"])
piv.to_csv(os.path.join(RES, "exp2_carry_vs_gap.csv"), index=False)
S["exp2_carry"] = {}
for h in (1, 2, 4):
    p = piv[piv.h == h]
    q = pd.qcut(p.cs, 3, labels=["low", "mid", "high"])
    S["exp2_carry"][h] = dict(
        mean_carry_share=float(p.cs.mean()),
        by_tercile={str(k): dict(cs=float(v.cs.mean()), H_GBMD=float(v["H|GBM-D"].mean()),
                                 GBM_A=float(v["GBM-A"].mean()), ARIMA=float(v["ARIMA"].mean()))
                    for k, v in p.groupby(q)})

# --------------------------------------------------------------------------- conformal intervals
INT_METHODS = ["H|GBM-D", "K|GBM-D", "Combo", "GBM-AK", "GBM-A", "ARIMA", "ETS", "H|SN"]
ALPHAS = (0.2, 0.05)


KINDS = ("standard", "volatility", "kernel", "kernel-sd")


def sigma_hat(df, kind):
    """Lender-and-origin-specific scale for normalised conformal scores.
    standard   : 1 (plain split conformal on |log error|)
    volatility : robust disbursal volatility only
    kernel     : (1 - carry share) x robust disbursal volatility + in-sample kernel misfit
    kernel-sd  : as kernel but with the (non-robust) standard deviation of disbursal growth"""
    cs = df[f"cshare_{CS}"].clip(0, 1).values
    if kind == "standard":
        return np.ones(len(df))
    if kind == "volatility":
        return df.sDr.values + 0.005
    if kind == "kernel":
        return (1 - cs) * df.sDr.values + df[f"s0_{CS}"].values
    return (1 - cs) * df.sD.values + df[f"s0_{CS}"].values


def cq(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])


def interval_eval(t, half, alpha):
    lo, hi = t.fc.values * np.exp(-half), t.fc.values * np.exp(half)
    y = t.actual.values
    cover = (y >= lo) & (y <= hi)
    isc = ((hi - lo) + 2 / alpha * np.clip(lo - y, 0, None) + 2 / alpha * np.clip(y - hi, 0, None)) / y * 100
    return cover, (hi - lo) / y * 100, isc


def cv_select(c, alpha):
    """2-fold cross-fitting over calibration lenders: pick the scale with lowest interval score."""
    lenders = np.array(sorted(c.lender.unique()))
    rng = np.random.default_rng(0)
    fold = dict(zip(lenders, rng.permutation(len(lenders)) % 2))
    fo = c.lender.map(fold).values
    score = {}
    for kind in KINDS:
        sc = []
        for k in (0, 1):
            a, b = c[fo == k], c[fo != k]
            q = cq(np.abs(a["le"].values) / sigma_hat(a, kind), alpha)
            _, _, isc = interval_eval(b, q * sigma_hat(b, kind), alpha)
            sc.append(isc.mean())
        score[kind] = float(np.mean(sc))
    return min(score, key=score.get), score


qtab, irows, sel_rows = {}, [], []
for m in INT_METHODS:
    for h in (1, 2, 4):
        c = cal[(cal.method == m) & (cal.setting == "forecast") & (cal.h == h)]
        t = test[(test.method == m) & (test.setting == "forecast") & (test.h == h)].copy()
        for alpha in ALPHAS:
            best, cvs = cv_select(c, alpha)
            sel_rows.append(dict(method=m, h=h, alpha=alpha, selected=best, **{f"cv_{k}": v for k, v in cvs.items()}))
            qs = {kind: cq(np.abs(c["le"].values) / sigma_hat(c, kind), alpha) for kind in KINDS}
            qtab[f"{m}|{h}|{alpha}"] = dict(q=qs, selected=best)
            for kind in KINDS + ("selected",):
                kk = best if kind == "selected" else kind
                cover, width, isc = interval_eval(t, qs[kk] * sigma_hat(t, kk), alpha)
                tt_ = t.assign(cover=cover, width=width, iscore=isc)
                for grp, gg in [("all", tt_)] + list(tt_.groupby("regime")):
                    irows.append(dict(method=m, h=h, alpha=alpha, kind=kind, group=grp,
                                      coverage=gg.cover.mean(), width=gg.width.mean(),
                                      iscore=gg.iscore.mean()))
it = pd.DataFrame(irows)
it.to_csv(os.path.join(TAB, "table_exp2_intervals.csv"), index=False)
pd.DataFrame(sel_rows).to_csv(os.path.join(TAB, "table_exp2_interval_selection.csv"), index=False)
with open(os.path.join(RES, "conformal_q.json"), "w") as fh:
    json.dump(dict(CS=CS, q=qtab), fh, indent=1)
# conditional-coverage dispersion across regimes (80% intervals)
disp = it[(it.alpha == 0.2) & (it.group != "all")].groupby(["method", "h", "kind"]).coverage.agg(lambda x: x.max() - x.min())
S["exp2_interval_regime_spread"] = {f"{a}|{b}|{c}": float(v) for (a, b, c), v in disp.items() if a in ("H|GBM-D", "GBM-A", "Combo")}

# --------------------------------------------------------------------------- Exp 3 (real)
rf = os.path.join(RES, "real_forecasts.csv")
if os.path.exists(rf):
    r = rename(pd.read_csv(rf))
    rt = r.groupby(["lender", "setting", "method", "h"]).ape.mean().unstack("h").reset_index()
    rt.columns = [c if isinstance(c, str) else f"MAPE h={c}" for c in rt.columns]
    rt.to_csv(os.path.join(TAB, "table_real_accuracy.csv"), index=False)
    S["real_n_forecasts"] = r[r.method == "RW"].groupby(["lender", "h"]).size().to_dict()
    S["real_n_forecasts"] = {str(k): int(v) for k, v in S["real_n_forecasts"].items()}
    # coverage of simulation-calibrated intervals on the real lenders
    rows = []
    for m in INT_METHODS:
        for h in (1, 2, 4):
            t = r[(r.method == m) & (r.setting == "forecast") & (r.h == h)]
            for alpha in ALPHAS:
                q = qtab[f"{m}|{h}|{alpha}"]
                for kind in KINDS + ("selected",):
                    kk = q["selected"] if kind == "selected" else kind
                    half = q["q"][kk] * sigma_hat(t, kk)
                    cover = np.abs(t["le"].values) <= half
                    for lender, idx in t.groupby("lender").groups.items():
                        sel = t.index.get_indexer(idx)
                        rows.append(dict(lender=lender, method=m, h=h, alpha=alpha, kind=kind,
                                         coverage=cover[sel].mean(), width=float(np.mean(2 * half[sel]) * 100),
                                         n=len(sel)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table_real_intervals.csv"), index=False)

with open(os.path.join(RES, "intext_stats.json"), "w") as fh:
    json.dump(S, fh, indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:3000])

# --------------------------------------------------------------------------- candidate-set sensitivity
sens = []
for src, path in [("simulation (test)", "exp2_forecasts.csv"), ("real", "real_forecasts.csv")]:
    d = pd.read_csv(os.path.join(RES, path))
    if src.startswith("sim"):
        d = d[d.set == "test"]
    else:
        d = d.assign(set="real")
    for cs in ("CS1", "CS2"):
        for m, setting in [(f"K[{cs}]", "known"), (f"H[{cs}]", "known"), (f"H|GBM-D[{cs}]", "forecast"),
                           (f"Combo[{cs}]", "forecast")]:
            x = d[(d.method == m) & (d.setting == setting)]
            grp = ["lender"] if src == "real" else []
            for key, g_ in (x.groupby("lender") if src == "real" else [("all", x)]):
                lm = g_.groupby(["lender", "h"]).ape.mean().reset_index().groupby("h").ape.mean()
                sens.append(dict(source=src, lender=key, cs=cs, method=m.split("[")[0], setting=setting,
                                 **{f"MAPE h={h}": lm.get(h, np.nan) for h in (1, 2, 4)}))
pd.DataFrame(sens).to_csv(os.path.join(TAB, "table_cs_sensitivity.csv"), index=False)


# --------------------------------------------------------------------------- seed robustness
seed_rows = []
for seed in (0, 1, 2):
    path = os.path.join(RES, "exp2_forecasts.csv" if seed == 0 else f"exp2_forecasts_seed{seed}.csv")
    if not os.path.exists(path):
        continue
    d = rename(pd.read_csv(path))
    d = d[(d.set == "test") & (d.setting == "forecast")]
    lm = d.groupby(["method", "h", "lender"]).ape.mean().reset_index()
    for h in (1, 2, 4):
        piv = lm[lm.h == h].pivot(index="lender", columns="method", values="ape")
        seed_rows.append(dict(seed=seed, h=h, kml=piv["H|GBM-D"].mean(), gbm=piv["GBM-A"].mean(),
                              combo=piv["Combo"].mean(),
                              kml_vs_gbm=1 - piv["H|GBM-D"].mean() / piv["GBM-A"].mean(),
                              p_kml_vs_gbm=wilcoxon(piv["H|GBM-D"], piv["GBM-A"]).pvalue,
                              combo_vs_gbm=1 - piv["Combo"].mean() / piv["GBM-A"].mean(),
                              p_combo_vs_gbm=wilcoxon(piv["Combo"], piv["GBM-A"]).pvalue))
pd.DataFrame(seed_rows).to_csv(os.path.join(TAB, "table_seed_robustness.csv"), index=False)
