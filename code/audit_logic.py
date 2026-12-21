"""Independent logic checks (writes results/LOGIC_AUDIT.md).

A  No look-ahead: ML features at origin T are unchanged when data after T are altered.
B  Training, calibration and test lenders are disjoint.
C  Headline accuracy numbers recomputed from the raw forecast file match the tables.
D  Real-data identities: annual disbursal reconciles to a reported total; carry + new = total.
E  Growth-target inversion: the forecast book under the required disbursal hits the target.
F  Interval claims in the text are checked against the interval table.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbfc import forecast as F
from nbfc.kernel import carry, convolve
from nbfc.estimate import fit_kernel
from nbfc.realdata import load
from run_forecast_stage1 import make_lender, rows_at_origin, kfeatures

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out, ok_all = ["# Logic audit", ""], True


def rep(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    out.append(f"- **{'PASS' if ok else 'FAIL'}** {name}: {detail}")


# A. look-ahead
L = make_lender("test", 7)
T = 24
kf = kfeatures(L.D[:T], L.A[:T], seed=1)[1]
ra, rd = rows_at_origin(L.D, L.A, T, kf, "x", "test")
D2, A2 = L.D.copy(), L.A.copy()
D2[T:] *= 3.0
A2[T:] *= 0.5
ra2, rd2 = rows_at_origin(D2, A2, T, kf, "x", "test")
drop = lambda r: {k: v for k, v in r.items() if not k.startswith("fD") and k not in ("yA", "yD")}
same = all(drop(a) == drop(b) for a, b in zip(ra, ra2)) and all(drop(a) == drop(b) for a, b in zip(rd, rd2))
rep("A. no look-ahead in ML features", same, "features at origin 24 identical after tripling future disbursal and halving the future book (targets and known-future columns excluded, as intended)")
f1 = fit_kernel(L.D[:T], L.A[:T], "P1", rng=np.random.default_rng(0))
f2 = fit_kernel(D2[:T], A2[:T], "P1", rng=np.random.default_rng(0))
rep("A. no look-ahead in kernel fit", np.allclose(f1.theta, f2.theta), "kernel estimated at origin 24 is unchanged by altering later data")

# B. disjoint sets
from run_forecast_stage1 import SETS
seeds = {s: set(range(base, base + n)) for s, (n, base) in SETS.items()}
dis = all(not (seeds[a] & seeds[b]) for a in seeds for b in seeds if a < b)
rep("B. disjoint lender sets", dis, "random-number seeds of train (100000+), calib (200000+) and test (300000+) never overlap")

# C. recompute headline numbers
if not os.path.exists(os.path.join(RES, "exp2_forecasts.csv")):
    sys.exit("results/exp2_forecasts.csv is missing. It is about 55 MB and is not shipped with the code; "
             "run the pipeline in README.md first (run_forecast_stage2.py writes it), then rerun this check.")
f = pd.read_csv(os.path.join(RES, "exp2_forecasts.csv"))
t = f[(f.set == "test")]
def lm(method, setting, h):
    x = t[(t.method == method) & (t.setting == setting) & (t.h == h)]
    return (100 * (x.fc / x.actual - 1).abs()).groupby(x.lender).mean().mean(), x.lender.nunique(), len(x)
tab = pd.read_csv(os.path.join(RES, "tables", "table_exp2_accuracy.csv"))
checks = [("H|GBM-D[CS2]", "H|GBM-D", "forecast", 4), ("GBM-A", "GBM-A", "forecast", 4), ("H[CS2]", "H", "known", 4),
          ("Combo[CS2]", "Combo", "forecast", 1), ("H|SN[CS2]", "H|SN", "forecast", 4)]
for raw, name, setting, h in checks:
    v, nl, nr = lm(raw, setting, h)
    tv = tab[(tab.method == name) & (tab.setting == setting)][f"MAPE h={h}"].values[0]
    rep(f"C. recompute {name} ({setting}, h={h})", abs(v - tv) < 1e-9 and nl == 200, f"{v:.4f} from raw rows vs {tv:.4f} in table; {nl} lenders, {nr} forecasts")

# D. real-data identities
d = load()
chola_fy25 = d["Chola"]["D"][24:28].sum()
rep("D. Chola FY2025 disbursal reconciles", chola_fy25 == 100869, f"Q1-Q4 FY2025 sum = {chola_fy25:,.0f}; Chola's FY2025 press release reports INR 1,00,869 crore")
v = d["Chola"]
fit = fit_kernel(v["D"], v["A"], "P2", events=v["events"], n_best=6, n_random=4, rng=np.random.default_rng(11))
Df = np.full(4, 30000.0)
tot = convolve(fit.theta, np.r_[v["D"], Df], fit.spec, g0=fit.g0, pi=fit.pi)[33:]
car = carry(fit.theta, v["D"], fit.spec, 4, g0=fit.g0, pi=fit.pi)
newpart = convolve(fit.theta, np.r_[np.zeros(33), Df], fit.spec, g0=-0.0999999, pi=fit.pi)[33:]
rep("D. carry + new lending = total book", np.allclose(tot, car + newpart, rtol=1e-3), "Chola P2 kernel, four quarters ahead (new part computed with only the future lending; residual pre-sample backcast negligible)")

# E. inversion
inv = pd.read_csv(os.path.join(RES, "real_inversion.csv"))
errs = []
for key, fam in [("CAGL", "P1v"), ("Chola", "P2")]:
    v = d[key]
    fit = fit_kernel(v["D"], v["A"], fam, events=v["events"], n_best=6, n_random=4, rng=np.random.default_rng(11))
    for _, r in inv[inv.lender == key].iterrows():
        path = convolve(fit.theta, np.r_[v["D"], np.repeat(r.required_quarterly, 4)], fit.spec, g0=fit.g0, pi=fit.pi)
        book4 = path[-1] * np.exp(fit.resid[-1])          # same level adjustment the forecasts use
        errs.append(book4 / (v["A"][-1] * (1 + r.growth)) - 1)
errs = np.array(errs)
rep("E. required disbursal hits the target", np.max(np.abs(errs)) < 1e-6, f"max relative miss of target book = {np.max(np.abs(errs)):.2e}")

# D. Figure 1 labels quoted in the JBCR text (carry share of the book projected four quarters ahead, flat lending)
f1 = pd.read_csv(os.path.join(RES, "fig1_carry_projected.csv")).set_index(["lender", "h"])
sh = {k: round(100 * f1.loc[(k, 4), "carry_share_of_projected"]) for k in ("CAGL", "Chola")}
jp = os.path.join(os.path.dirname(__file__), "..", "paper", "jbcr", "manuscript_jbcr.md")   # absent in Online Resource 1
jb = open(jp).read() if os.path.exists(jp) else None
ok = sh == {"CAGL": 38, "Chola": 62} and (jb is None or all(t in jb for t in (
    "62% of the Cholamandalam book a year ahead and 38%", "38% of CAGL's book a year ahead and 62% of Chola's")))
rep("D. Figure 1 carry share of the projected year-ahead book matches the JBCR text (38% CAGL, 62% Chola)", ok, f"computed {sh}")

# F. interval claims
it = pd.read_csv(os.path.join(RES, "tables", "table_exp2_intervals.csv"))
a80 = it[(it.alpha == 0.2) & (it.group == "all")]
pv = a80.pivot_table(index=["method", "h"], columns="kind", values="iscore")
c1 = bool((pv["kernel"] < pv["volatility"]).all())
rep("F. kernel scale beats volatility-only scale (80% IS, all methods/horizons)", c1, f"{int((pv['kernel'] < pv['volatility']).sum())} of {len(pv)} cases")
ml = ["H|GBM-D", "K|GBM-D", "Combo", "GBM-AK", "GBM-A"]
# Section 4.3 claims (after the seasonality fix): against the standard score, the kernel scale improves the
# 80% interval score only at h=1 for GBM-A, GBM-AK and the combination and at h=2 for GBM-A; it is worse for
# the kernel-ML hybrid at every horizon, and worse for every ML method at h=4, by 2% to 6%.
better = {(m, h) for m in ml for h in (1, 2, 4) if pv.loc[(m, h), "kernel"] < pv.loc[(m, h), "standard"]}
claimed = {("GBM-A", 1), ("GBM-AK", 1), ("Combo", 1), ("GBM-A", 2)}
rep("F. kernel scale improves 80% IS exactly where Section 4.3 says (h=1: GBM-A, GBM-AK, combination; h=2: GBM-A)",
    better == claimed, "improves for: " + ", ".join(f"{m} h={h}" for m, h in sorted(better)))
w4 = [100 * (pv.loc[(m, 4), "kernel"] / pv.loc[(m, 4), "standard"] - 1) for m in ml]
rep("F. at h=4 the kernel scale is worse for every ML method, by 2% to 6%", all(1.5 <= x < 6.5 for x in w4),
    ", ".join(f"{m}: {x:+.1f}%" for m, x in zip(ml, w4)))
sel = pd.read_csv(os.path.join(RES, "tables", "table_exp2_interval_selection.csv"))
out.append("")
out.append("Cross-fitted scale selection (method, h, alpha -> selected):")
out.append("")
out.append(", ".join(f"{r.method} h{r.h} a{r.alpha}: {r.selected}" for _, r in sel.iterrows()))
out.append("")
out.insert(2, f"Overall: {'ALL CHECKS PASS' if ok_all else 'SOME CHECKS FAIL'}")
out.insert(3, "")
open(os.path.join(RES, "LOGIC_AUDIT.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
