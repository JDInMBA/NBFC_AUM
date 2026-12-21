"""Render the manuscript tables as Markdown pipe tables from the result files."""
import json
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAB = os.path.join(RES, "tables")
S = json.load(open(os.path.join(RES, "intext_stats.json")))
CS = S["exp2_cs_choice"]["chosen"]


def md(df, align=None):
    cols = list(df.columns)
    align = align or ["l"] + ["r"] * (len(cols) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(sep) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(x) for x in r.values) + " |")
    return "\n".join(lines)


def f2(x):
    return "" if pd.isna(x) else f"{x:.2f}"


def t_exp1():
    t = pd.read_csv(os.path.join(TAB, "table_exp1.csv"))
    out = pd.DataFrame({
        "Disbursal regime": t.regime.str.capitalize(),
        "Book noise": (100 * t.sigma_A).map(lambda x: f"{x:.1f}%"),
        "Kernel P1 MAE": t["Structural P1 MAE"].map(f2),
        "Kernel P1 bias": t["Structural P1 bias"].map(f2),
        "BIC(P1,P2) MAE": t["BIC(P1,P2) MAE"].map(f2),
        "Shortcut MAE": t["Shortcut 4q MAE"].map(f2),
        "Shortcut bias": t["Shortcut 4q bias"].map(f2),
        "Non-param. MAE": t["Non-param. MAE"].map(f2),
        "Kernel RMSE (P1)": t["Kernel RMSE P1"].map(f2),
    })
    return md(out)


NAMES = {"Combo": "Combination", "H|GBM-D": "Kernel-ML hybrid",
         "K|GBM-D": "Kernel-ML", "GBM-AK": "GBM-AK (GBM + kernel features)", "GBM-A": "GBM-A",
         "GBM-A|GBM-D": "GBM-A fed GBM-D disbursal", "ARIMA": "ARIMA", "ADL|GBM-D": "ADL fed GBM-D disbursal",
         "ETS": "ETS (damped trend)", "MLP-A": "MLP-A", "Drift": "Drift", "K|SN": "Kernel, naive disbursal",
         "H|SN": "Kernel hybrid, naive disbursal", "ADL|SN": "ADL, naive disbursal", "RW": "Random walk",
         "H": "Kernel hybrid", "K": "Kernel (structural)", "ADL": "ADL",
         "H|ETS-D": "Kernel hybrid, ETS disbursal", "K|ETS-D": "Kernel, ETS disbursal",
         "Combo-A": "Combination (kernel-ML hybrid, GBM-A)",
         "Ctrl GBM-A+ARIMA": "Control: GBM-A + ARIMA", "Ctrl GBM-A+MLP-A": "Control: GBM-A + MLP-A",
         "Ctrl GBM-A+ADL|GBM-D": "Control: GBM-A + ADL fed GBM-D",
         "Ctrl GBM-A+GBM-A|GBM-D": "Control: GBM-A + GBM-A fed GBM-D"}
EXCL = ("Combo-A", "K|ETS-D", "Ctrl GBM-A+MLP-A", "Ctrl GBM-A+ADL|GBM-D")


def t_exp2():
    t = pd.read_csv(os.path.join(TAB, "table_exp2_accuracy.csv"))
    rows = []
    for setting, lab in [("forecast", "Future disbursal forecast"), ("known", "Future disbursal known")]:
        x = t[(t.setting == setting) & ~t.method.isin(EXCL)].sort_values("MAPE h=4")
        if setting == "known":
            x = x[~x.method.isin(["ARIMA", "ETS", "Drift", "RW"])]
        for _, r in x.iterrows():
            rows.append({"Setting": lab, "Method": NAMES.get(r.method, r.method),
                         "MAPE h=1": f2(r["MAPE h=1"]), "MAPE h=2": f2(r["MAPE h=2"]),
                         "MAPE h=4": f2(r["MAPE h=4"]), "MASE h=4": f2(r["MASE h=4"])})
            lab = ""
    return md(pd.DataFrame(rows), ["l", "l", "r", "r", "r", "r"])


def t_pairs():
    p = pd.read_csv(os.path.join(TAB, "table_exp2_pairs.csv"))
    keep = [("forecast", "H|GBM-D", "H|SN"), ("forecast", "H|GBM-D", "H|ETS-D"), ("forecast", "H|GBM-D", "ADL|GBM-D"),
            ("forecast", "H|GBM-D", "GBM-A|GBM-D"), ("forecast", "H|GBM-D", "GBM-A"),
            ("forecast", "Combo", "GBM-A"), ("forecast", "Combo", "GBM-AK"), ("forecast", "Combo", "H|GBM-D"),
            ("forecast", "Combo", "Ctrl GBM-A+ARIMA"), ("forecast", "Combo", "Ctrl GBM-A+GBM-A|GBM-D"),
            ("forecast", "GBM-AK", "GBM-A"), ("known", "H", "GBM-AK"), ("known", "H", "ADL")]
    t = pd.read_csv(os.path.join(TAB, "table_exp2_tests.csv"))
    rows = []
    for s, a, b in keep:
        r = {"Comparison (A vs B)": f"{NAMES[a]} vs {NAMES[b]}",
             "Setting": "forecast D" if s == "forecast" else "known D"}
        for h in (1, 2, 4):
            q = p[(p.setting == s) & (p.a == a) & (p.b == b) & (p.h == h)].iloc[0]
            pv = q.p_holm
            star = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            r[f"h={h}"] = f"{100 * q.rel_reduction:+.1f}% ({100 * q.win_rate:.0f}%){star}"
        rows.append(r)
    return md(pd.DataFrame(rows), ["l", "l", "r", "r", "r"])


def t_intervals():
    it = pd.read_csv(os.path.join(TAB, "table_exp2_intervals.csv"))
    rows = []
    for m in ("H|GBM-D", "Combo", "GBM-A", "ARIMA"):
        for h in (1, 4):
            for kind, lab in [("standard", "standard"), ("kernel", "kernel-scaled")]:
                x = it[(it.method == m) & (it.h == h) & (it.alpha == 0.2) & (it.kind == kind)].set_index("group")
                y = it[(it.method == m) & (it.h == h) & (it.alpha == 0.05) & (it.kind == kind)].set_index("group")
                rows.append({"Method": NAMES[m], "h": h, "Scores": lab,
                             "Cov. 80% all": f"{100 * x.loc['all', 'coverage']:.1f}",
                             "smooth": f"{100 * x.loc['smooth', 'coverage']:.1f}",
                             "shock": f"{100 * x.loc['shock', 'coverage']:.1f}",
                             "volatile": f"{100 * x.loc['volatile', 'coverage']:.1f}",
                             "Width 80%": f"{x.loc['all', 'width']:.1f}",
                             "IS 80%": f"{x.loc['all', 'iscore']:.2f}",
                             "Cov. 95%": f"{100 * y.loc['all', 'coverage']:.1f}",
                             "IS 95%": f"{y.loc['all', 'iscore']:.2f}"})
    return md(pd.DataFrame(rows), ["l", "r", "l"] + ["r"] * 8)


def t_real_fits():
    t = pd.read_csv(os.path.join(RES, "real_fits.csv"))
    lab = {"T": "T", "lam": "λ"}
    rows = []
    for _, r in t.iterrows():
        th = json.loads(r.theta)
        if r.family == "P1":
            par = f"T = {th[0]:.1f}, λ = {th[1]:.3f}"
            life = f"{r.life_mid:.2f}"
        elif r.family == "P2":
            par = f"T1 = {th[0]:.1f}, T2 = {th[1]:.1f}, w = {th[2]:.3f}, λ = {th[3]:.3f}"
            life = f"{r.life_mid:.2f}"
        else:
            par = f"T(Q1 FY19) = {r.T_first_m / 3:.1f}, T(Q1 FY27) = {r.T_last_m / 3:.1f}, b = {th[1]:.4f}, λ = {th[2]:.3f}"
            life = f"{r.life_first:.2f} to {r.life_last:.2f}"
        rows.append({"Lender": "CreditAccess Grameen" if r.lender == "CAGL" else "Cholamandalam",
                     "Family": r.family, "Parameters (tenors in quarters)": par, "Portfolio life (q)": life,
                     "π": "0.75 (fixed)" if r.lender == "Chola" else f"{r.pi:.2f}",
                     "g0": f"{r.g0:.3f}", "RMSE (%)": f"{r.rmse_pct:.2f}", "BIC": f"{r.bic:.1f}"})
    return md(pd.DataFrame(rows), ["l", "l", "l", "r", "r", "r", "r", "r"])


def t_valid():
    v = pd.read_csv(os.path.join(RES, "real_validation.csv"))
    v = v[~v.measure.str.contains(r"\[P1\]")]
    rows = []
    for _, r in v.iterrows():
        unit = "months" if "term" in r.measure else "% of book"
        rows.append({"Lender": "CreditAccess Grameen" if r.lender == "CAGL" else "Cholamandalam",
                     "Measure": r.measure.replace(" [P2]", "").replace(" (months)", ""), "Date": r.quarter,
                     "Model": f"{r.model:.1f}", "Disclosed": f"{r.disclosed:.1f}", "Unit": unit})
    return md(pd.DataFrame(rows), ["l", "l", "l", "r", "r", "l"])


KEEP_F = ["Combo", "H|GBM-D", "H|ETS-D", "K|SN", "ADL|GBM-D", "ADL|SN", "GBM-AK", "GBM-A", "MLP-A", "ARIMA", "ETS", "Drift", "RW"]
KEEP_K = ["H", "K", "ADL", "GBM-AK", "GBM-A", "MLP-A"]


def t_real_acc():
    r = pd.read_csv(os.path.join(TAB, "table_real_accuracy.csv"))
    keep_f, keep_k = KEEP_F, KEEP_K
    rows = []
    for setting, keep, lab in [("forecast", keep_f, "forecast"), ("known", keep_k, "known")]:
        for m in keep:
            row = {"Disbursal": lab, "Method": NAMES[m]}
            for lender, ln in [("CAGL", "CAGL"), ("Chola", "Chola")]:
                x = r[(r.lender == lender) & (r.setting == setting) & (r.method == m)]
                for h in (1, 2, 4):
                    row[f"{ln} h={h}"] = f2(x[f"MAPE h={h}"].values[0])
            rows.append(row)
            lab = ""
    df = pd.DataFrame(rows)
    # bold the best per column within each setting
    for setting_rows in (range(0, len(keep_f)), range(len(keep_f), len(rows))):
        idx = list(setting_rows)
        for c in df.columns[2:]:
            vals = df.loc[idx, c].astype(float)
            b = vals.idxmin()
            df.loc[b, c] = f"**{df.loc[b, c]}**"
    return md(df, ["l", "l"] + ["r"] * 6)


def t_inv():
    t = pd.read_csv(os.path.join(RES, "real_inversion.csv"))
    rows = []
    for _, r in t.iterrows():
        rows.append({"Lender": "CreditAccess Grameen" if r.lender == "CAGL" else "Cholamandalam",
                     "Target 4-quarter book growth": f"{100 * r.growth:.0f}%",
                     "Required quarterly disbursal (kernel)": f"{r.required_quarterly:,.0f}",
                     "Target ÷ portfolio life": f"{r.naive_req_life:,.0f} ({100 * (r.naive_req_life / r.required_quarterly - 1):+.0f}%)",
                     "Target ÷ (book/disbursal ratio)": f"{r.naive_req_ratio:,.0f} ({100 * (r.naive_req_ratio / r.required_quarterly - 1):+.0f}%)",
                     "Mean disbursal, last 4 quarters": f"{r.last4_mean:,.0f}"})
    return md(pd.DataFrame(rows), ["l", "r", "r", "r", "r", "r"])


def t_comb():
    c = json.load(open(os.path.join(RES, "combinations.json")))
    nm = lambda x: " + ".join(NAMES.get(m, m) for m in x.split(" + "))
    rows = []
    for h in ("1", "2", "4"):
        v = c[h]
        p = v["p_selected_vs_no_kernel"]
        rows.append({"h": h, "Selected on calibration lenders": nm(v["selected"]),
                     "Test MAPE": f2(v["selected_test"]),
                     "Best combination without kernel (by calibration)": nm(v["best_no_kernel_by_calib"]),
                     "Test MAPE ": f2(v["best_no_kernel_test"]),
                     "Wilcoxon p": "same" if p != p else f"{p:.3g}",
                     "Best single (by calibration), test MAPE": f"{NAMES.get(v['best_single_by_calib'], v['best_single_by_calib'])}, {v['best_single_test']:.2f}"})
    return md(pd.DataFrame(rows), ["r", "l", "r", "l", "r", "r", "l"])


def t_seed():
    t = pd.read_csv(os.path.join(TAB, "table_seed_robustness.csv"))
    rows = []
    for _, r in t.iterrows():
        rows.append({"Seed": int(r.seed), "h": int(r.h), "Kernel-ML hybrid": f2(r.kml), "GBM-A": f2(r.gbm),
                     "Combination": f2(r.combo),
                     "Kernel-ML vs GBM-A": f"{100 * r.kml_vs_gbm:+.1f}% (p = {r.p_kml_vs_gbm:.2f})",
                     "Combination vs GBM-A": f"{100 * r.combo_vs_gbm:+.1f}% (p = {r.p_combo_vs_gbm:.3f})"})
    return md(pd.DataFrame(rows), ["r", "r", "r", "r", "r", "r", "r"])


def t_vacc():
    t = pd.read_csv(os.path.join(TAB, "table_exp2_accuracy.csv"))
    sel = [("known", "H", "Kernel hybrid"), ("known", "GBM-AK", "Best ML model (GBM-AK)"), ("known", "ADL", "Distributed-lag regression (ADL)"),
           ("forecast", "Combo", "Combination: kernel-ML hybrid + GBM-AK"), ("forecast", "H|GBM-D", "Kernel-ML hybrid"),
           ("forecast", "GBM-A", "Gradient boosting on AUM (GBM-A)"), ("forecast", "Ctrl GBM-A+ARIMA", "Control combination: GBM-A + ARIMA"),
           ("forecast", "ARIMA", "ARIMA on AUM"), ("forecast", "H|SN", "Kernel with seasonal-naive disbursal"), ("forecast", "RW", "Random walk")]
    rows, last = [], None
    for setting, m, lab in sel:
        r = t[(t.setting == setting) & (t.method == m)].iloc[0]
        rows.append({"Future disbursal": ("known (plan)" if setting == "known" else "forecast") if setting != last else "",
                     "Method": lab, "1 quarter": f2(r["MAPE h=1"]), "2 quarters": f2(r["MAPE h=2"]), "4 quarters": f2(r["MAPE h=4"])})
        last = setting
    return md(pd.DataFrame(rows), ["l", "l", "r", "r", "r"])


def t_vreal():
    fits = pd.read_csv(os.path.join(RES, "real_fits.csv"))
    car = pd.read_csv(os.path.join(RES, "real_carry.csv"))
    r = pd.read_csv(os.path.join(TAB, "table_real_accuracy.csv"))
    val = pd.read_csv(os.path.join(RES, "real_validation.csv"))
    out = {}
    for key, lab in [("CAGL", "CreditAccess Grameen"), ("Chola", "Cholamandalam")]:
        f = fits[fits.lender == key].sort_values("bic").iloc[0]
        life = f"{f.life_first:.2f} → {f.life_last:.2f}" if f.family == "P1v" else f"{f.life_mid:.2f}"
        c4 = car[(car.lender == key) & (car.h == 4)].carry_share_of_current.values[0]
        g = lambda m, h, st="forecast": r[(r.lender == key) & (r.setting == st) & (r.method == m)][f"MAPE h={h}"].values[0]
        if key == "CAGL":
            v = val[(val.lender == key) & (val.quarter == "Q1 FY27")].iloc[0]
            vtxt = f"Avg. remaining term, Jun 2026: {v.model:.1f} vs {v.disclosed:.1f} months"
        else:
            v = val[(val.lender == key) & val.measure.str.contains("1 year") & val.measure.str.contains("P2")].iloc[0]
            vtxt = f"Share due within 1 year, Jun 2026: {v.model:.1f}% vs {v.disclosed:.1f}%"
        out[lab] = {"Selected kernel": {"P1v": "tenor drifting by vintage", "P2": "two tenors", "P1": "one tenor"}[f.family],
                    "Fit error (RMSE of log book)": f"{f.rmse_pct:.2f}%",
                    "Portfolio life (quarters)": life,
                    "Book still outstanding after 4 quarters": f"{100 * c4:.0f}%",
                    "Model vs disclosed maturity": vtxt,
                    "4-quarter MAPE, disbursal forecast: kernel-ML hybrid / GBM-A / ARIMA": f"{g('H|GBM-D', 4):.2f} / {g('GBM-A', 4):.2f} / {g('ARIMA', 4):.2f}",
                    "4-quarter MAPE, disbursal known: kernel hybrid / ADL / GBM-A": f"{g('H', 4, 'known'):.2f} / {g('ADL', 4, 'known'):.2f} / {g('GBM-A', 4, 'known'):.2f}"}
    df = pd.DataFrame(out).reset_index().rename(columns={"index": ""})
    return md(df, ["l", "l", "l"])


def t_vinv():
    t = pd.read_csv(os.path.join(RES, "real_inversion.csv"))
    t = t[t.growth.isin([0.15, 0.20])]
    rows = []
    for _, r in t.iterrows():
        rows.append({"Lender": "CreditAccess Grameen" if r.lender == "CAGL" else "Cholamandalam",
                     "Target growth": f"{100 * r.growth:.0f}%",
                     "Required per quarter (kernel)": f"{r.required_quarterly:,.0f}",
                     "Book ÷ life rule": f"{r.naive_req_life:,.0f} ({100 * (r.naive_req_life / r.required_quarterly - 1):+.0f}%)",
                     "Book ÷ turnover-ratio rule": f"{r.naive_req_ratio:,.0f} ({100 * (r.naive_req_ratio / r.required_quarterly - 1):+.0f}%)",
                     "Last-4-quarter average": f"{r.last4_mean:,.0f}"})
    return md(pd.DataFrame(rows), ["l", "r", "r", "r", "r", "r"])


def t_seas_sens():
    """Appendix D: key Experiment 2 results under three seasonal designs (run_seasonal_sensitivity.py)."""
    d = pd.read_csv(os.path.join(TAB, "table_seasonal_sensitivity.csv"))
    ws = sorted(d.weight.unique())
    head = {w: ("w = 0 (main design)" if w == 0 else f"w = {w:g}") for w in ws}
    star = lambda pv: "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
    spec = [("forecast", "H|GBM-D", "H|SN", (4,)), ("forecast", "H|GBM-D", "H|ETS-D", (1, 4)),
            ("forecast", "H|GBM-D", "GBM-A", (1, 4)), ("forecast", "Combo", "GBM-A", (1, 4)),
            ("forecast", "Combo", "Ctrl GBM-A+ARIMA", (1, 4)), ("known", "H", "GBM-AK", (4,))]
    rows = []
    for s, a, b, hs in spec:
        for h in hs:
            r = {"Result": f"{NAMES[a]} vs {NAMES[b]}" + (" (known D)" if s == "known" else ""), "h": h}
            for w in ws:
                q = d[(d.kind == "pair") & (d.weight == w) & (d.setting == s) & (d.a == a) & (d.b == b) & (d.h == h)].iloc[0]
                r[head[w]] = f"{100 * q.rel_reduction:+.1f}%{star(q.p_holm)}"
            rows.append(r)
    for h in (1, 2, 4):
        r = {"Result": "Most accurate method in Table 4", "h": h}
        for w in ws:
            q = d[(d.kind == "best") & (d.weight == w) & (d.h == h)].iloc[0]
            r[head[w]] = f"{NAMES.get(q.a, q.a)} ({q.mape_a:.2f})"
        rows.append(r)
    return md(pd.DataFrame(rows), ["l", "r"] + ["r"] * len(ws))


def t_postsample():
    """JBCR only: one-quarter forecasts of Q2 FY2027 from origin Q1 FY2027 (run_postsample.py),
    same methods and rows as Table 10, next to each method's rolling-origin one-quarter MAPE."""
    p = pd.read_csv(os.path.join(RES, "postsample.csv"))
    r = pd.read_csv(os.path.join(TAB, "table_real_accuracy.csv"))
    rows = []
    for setting, keep, lab in [("forecast", KEEP_F, "forecast"), ("known", KEEP_K, "known")]:
        for m in keep:
            row = {"Disbursal": lab, "Method": NAMES[m]}
            for ln in ("CAGL", "Chola"):
                e = p[(p.lender == ln) & (p.setting == setting) & (p.method == m)].error_pct
                x = r[(r.lender == ln) & (r.setting == setting) & (r.method == m)]["MAPE h=1"]
                assert len(e) == 1 and len(x) == 1, (ln, setting, m)
                row[f"{ln} error, Q2 FY2027"] = f"{e.values[0]:+.2f}".replace("-", "−")   # typographic minus, as in the text
                row[f"{ln} rolling MAPE, h=1"] = f2(x.values[0])
            rows.append(row)
            lab = ""
    return md(pd.DataFrame(rows), ["l", "l", "r", "r", "r", "r"])


TABLES = dict(vacc=t_vacc, vreal=t_vreal, vinv=t_vinv, comb=t_comb, seed=t_seed, exp1=t_exp1, exp2=t_exp2, pairs=t_pairs, intervals=t_intervals, real_fits=t_real_fits,
              valid=t_valid, real_acc=t_real_acc, inv=t_inv, seas_sens=t_seas_sens,
              postsample=t_postsample)

if __name__ == "__main__":
    for k, f in TABLES.items():
        print(f"== {k}\n{f()}\n")
