"""Forecast-combination analysis (forecast-disbursal setting).

Candidate pool: every equal-weight geometric-mean combination of 2 or 3 members of
{Kernel-ML hybrid, GBM-A, GBM-AK, ARIMA, ETS, ADL fed GBM-D}. For each horizon the
combination with the lowest MAPE on the 100 CALIBRATION lenders is selected, then scored on
the 200 TEST lenders (so the choice never sees test data). Also reports every combination's
test MAPE and whether the kernel member matters. Output: results/tables/table_combinations.csv
"""
import itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(__file__), "..", "results")
CS = json.load(open(os.path.join(RES, "intext_stats.json")))["exp2_cs_choice"]["chosen"]
POOL = ["H|GBM-D", "GBM-A", "GBM-AK", "ARIMA", "ETS", "ADL|GBM-D"]


def load(path, sets):
    d = pd.read_csv(path)
    d = d[d.set.isin(sets) & (d.setting == "forecast")] if "set" in d else d[d.setting == "forecast"]
    d = d[~d.method.str.contains(r"\[") | d.method.str.contains(rf"\[{CS}\]")].copy()
    d["method"] = d.method.str.replace(rf"\[{CS}\]", "", regex=True)
    return d[d.method.isin(POOL)]


def combos():
    for r in (2, 3):
        yield from itertools.combinations(POOL, r)


def combo_ape(wide, members):
    lf = np.mean([np.log(wide[m]) for m in members], axis=0)
    return 100 * np.abs(np.exp(lf) / wide["actual"] - 1)


def lender_mape(df_key, ape):
    return pd.Series(ape, index=df_key.index).groupby(df_key.lender).mean()


def main():
    d = load(os.path.join(RES, "exp2_forecasts.csv"), ["calib", "test"])
    rows, sel = [], {}
    out = {}
    for h in (1, 2, 4):
        w = d[d.h == h].pivot_table(index=["set", "lender", "T"], columns="method", values="fc").reset_index()
        act = d[d.h == h].drop_duplicates(["set", "lender", "T"]).set_index(["set", "lender", "T"]).actual
        w["actual"] = act.loc[list(zip(w.set, w.lender, w["T"]))].values
        cal, tst = w[w.set == "calib"], w[w.set == "test"]
        scores = []
        for c in combos():
            cm = lender_mape(cal, combo_ape(cal, c)).mean()
            tm = lender_mape(tst, combo_ape(tst, c))
            scores.append((c, cm, tm))
            rows.append(dict(h=h, combination=" + ".join(c), has_kernel="H|GBM-D" in c,
                             calib_mape=cm, test_mape=tm.mean()))
        best = min(scores, key=lambda x: x[1])
        best_nok = min([s for s in scores if "H|GBM-D" not in s[0]], key=lambda x: x[1])
        single = {m: lender_mape(tst, 100 * np.abs(tst[m] / tst["actual"] - 1)) for m in POOL}
        bs = min(POOL, key=lambda m: lender_mape(cal, 100 * np.abs(cal[m] / cal["actual"] - 1)).mean())
        out[h] = dict(selected=" + ".join(best[0]), selected_test=best[2].mean(),
                      best_no_kernel_by_calib=" + ".join(best_nok[0]), best_no_kernel_test=best_nok[2].mean(),
                      p_selected_vs_no_kernel=float(wilcoxon(best[2], best_nok[2]).pvalue),
                      best_single_by_calib=bs, best_single_test=single[bs].mean(),
                      p_selected_vs_single=float(wilcoxon(best[2], single[bs]).pvalue),
                      oracle_best_test=min(s[2].mean() for s in scores))
    pd.DataFrame(rows).sort_values(["h", "calib_mape"]).to_csv(os.path.join(RES, "tables", "table_combinations.csv"), index=False)
    json.dump(out, open(os.path.join(RES, "combinations.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    t = pd.DataFrame(rows)
    for h in (1, 2, 4):
        print(h, t[t.h == h].sort_values("calib_mape").head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
