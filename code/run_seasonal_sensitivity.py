"""Appendix D: sensitivity of the Experiment 2 comparison to the seasonal design.

In the main design every simulated lender has a random seasonal shape (weight w = 0). Here a
share w of each lender's seasonal direction is a stylised fiscal-year-end shape common to all
lenders (nbfc/simulate.py, SEAS_COMMON_WEIGHT): w = 0.5 (partly shared) and w = 1 (one shape
for all). Every random draw is otherwise unchanged, so differences come from the seasonal
design alone. Only simulated test lenders are evaluated; the real-data application always
uses the main design, so no information about the real lenders enters these runs either.

    python run_seasonal_sensitivity.py            # both variants (~30 min on 4 cores), then summary
    python run_seasonal_sensitivity.py summary    # summary only, from the saved forecasts

Outputs: results/seasonal_sensitivity/w050/exp2_forecasts.csv.gz, .../w100/exp2_forecasts.csv.gz,
         results/tables/table_seasonal_sensitivity.csv
"""
import gzip, os, shutil, subprocess, sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
SENS = os.path.join(RES, "seasonal_sensitivity")
WEIGHTS = (0.5, 1.0)
# identical to the pre-specified family in compute_stats.py, so Holm adjustment matches Table 5
PAIRS = [("forecast", "H|GBM-D", "GBM-A"), ("forecast", "H|GBM-D", "GBM-AK"),
         ("forecast", "H|GBM-D", "H|SN"), ("forecast", "H|GBM-D", "ADL|GBM-D"),
         ("forecast", "H|GBM-D", "GBM-A|GBM-D"), ("forecast", "Combo", "H|GBM-D"),
         ("forecast", "Combo", "GBM-AK"), ("forecast", "Combo", "GBM-A"), ("forecast", "GBM-AK", "GBM-A"),
         ("forecast", "H|GBM-D", "ARIMA"), ("forecast", "H|GBM-D", "H|ETS-D"), ("forecast", "H|ETS-D", "H|SN"),
         ("forecast", "Combo", "Ctrl GBM-A+ARIMA"), ("forecast", "Combo", "Ctrl GBM-A+GBM-A|GBM-D"),
         ("known", "H", "ADL"), ("known", "H", "GBM-A"), ("known", "H", "GBM-AK"), ("known", "H", "K")]
TAB4 = ["Ctrl GBM-A+ARIMA", "Combo", "H|GBM-D", "K|GBM-D", "Ctrl GBM-A+GBM-A|GBM-D", "GBM-AK", "GBM-A",
        "GBM-A|GBM-D", "ARIMA", "ADL|GBM-D", "ETS", "MLP-A", "H|ETS-D", "Drift", "K|SN", "H|SN", "ADL|SN", "RW"]


def wdir(w):
    return os.path.join(SENS, f"w{int(round(100 * w)):03d}")


def run_variant(w):
    out = wdir(w)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, NBFC_SEAS_COMMON_WEIGHT=str(w), NBFC_RESULTS=out)
    for script in ("run_forecast_stage1.py", "run_forecast_stage2.py"):
        subprocess.run([sys.executable, script], cwd=HERE, env=env, check=True)
    src = os.path.join(out, "exp2_forecasts.csv")
    with open(src, "rb") as a, open(src + ".gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as b:
        shutil.copyfileobj(a, b)                      # mtime=0: the archive itself is reproducible
    for f in os.listdir(out):                         # keep only the compressed forecasts
        if not f.endswith(".csv.gz"):
            os.remove(os.path.join(out, f))


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run, m = 0.0, len(p)
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summarise(path, w):
    f = pd.read_csv(path)
    cal, test = f[f.set == "calib"], f[f.set == "test"]
    cs_score = {cs: cal[(cal.method == f"K[{cs}]") & (cal.setting == "known")].ape.mean() for cs in ("CS1", "CS2")}
    cs = min(cs_score, key=cs_score.get)              # same pre-specified calibration rule as the main run
    test = test[~test.method.str.contains(r"\[") | test.method.str.contains(rf"\[{cs}\]")].copy()
    test["method"] = test.method.str.replace(rf"\[{cs}\]", "", regex=True)
    lm = test.groupby(["setting", "method", "h", "lender"]).ape.mean().reset_index()
    rows = []
    for setting, a, b in PAIRS:
        for h in (1, 2, 4):
            piv = lm[(lm.setting == setting) & (lm.h == h)].pivot(index="lender", columns="method", values="ape")
            rows.append(dict(weight=w, kind="pair", setting=setting, a=a, b=b, h=h, mape_a=piv[a].mean(),
                             mape_b=piv[b].mean(), rel_reduction=1 - piv[a].mean() / piv[b].mean(),
                             win_rate=float((piv[a] < piv[b]).mean()), p=wilcoxon(piv[a], piv[b]).pvalue))
    pr = pd.DataFrame(rows)
    pr["p_holm"] = holm(pr.p.values)
    acc = lm.groupby(["setting", "method", "h"]).ape.mean().reset_index()
    best = []
    for h in (1, 2, 4):
        x = acc[(acc.setting == "forecast") & (acc.h == h) & acc.method.isin(TAB4)].sort_values("ape")
        best.append(dict(weight=w, kind="best", setting="forecast", a=x.method.iloc[0], b="", h=h, mape_a=x.ape.iloc[0]))
    acc = acc.rename(columns={"method": "a", "ape": "mape_a"}).assign(weight=w, kind="mape", b="")
    return pd.concat([pr, pd.DataFrame(best), acc], ignore_index=True).assign(cs=cs)


def main():
    if "summary" not in sys.argv:
        for w in WEIGHTS:
            run_variant(w)
    parts = [summarise(os.path.join(RES, "exp2_forecasts.csv"), 0.0)]
    parts += [summarise(os.path.join(wdir(w), "exp2_forecasts.csv.gz"), w) for w in WEIGHTS]
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(os.path.join(RES, "tables", "table_seasonal_sensitivity.csv"), index=False)
    k = out[(out.kind == "pair")]
    for w, g in k.groupby("weight"):
        r = lambda a, b, h: g[(g.a == a) & (g.b == b) & (g.h == h)].iloc[0]
        print(f"w={w}: kml vs ETS-D h4 {100*r('H|GBM-D','H|ETS-D',4).rel_reduction:+.1f}% (Holm p {r('H|GBM-D','H|ETS-D',4).p_holm:.3g});"
              f" kml vs GBM-A h4 {100*r('H|GBM-D','GBM-A',4).rel_reduction:+.1f}%; combo vs GBM-A h1 {100*r('Combo','GBM-A',1).rel_reduction:+.1f}%")


if __name__ == "__main__":
    main()
