"""Figures 1-7 for the manuscript (PNG, 300 dpi) from the result files."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from nbfc.estimate import fit_kernel
from nbfc.kernel import carry, convolve, quarterly_kernel
from nbfc.realdata import load

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left"})
with open(os.path.join(RES, "intext_stats.json")) as fh:
    STATS = json.load(fh)
CS = STATS["exp2_cs_choice"]["chosen"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: carry vs new
def fig1():
    data = load()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=False)
    rows = []
    for ax, key in zip(axes, ["CAGL", "Chola"]):
        v = data[key]
        fam = "P1v" if key == "CAGL" else "P2"
        f = fit_kernel(v["D"], v["A"], fam, events=v["events"], n_best=6, n_random=4,
                       rng=np.random.default_rng(11))
        n = len(v["A"])
        H = 8
        Dfut = np.repeat(np.mean(v["D"][-4:]), H)  # illustration: flat at last-year average
        tot = convolve(f.theta, np.concatenate([v["D"], Dfut]), f.spec, g0=f.g0, pi=f.pi)[n:]
        car = carry(f.theta, v["D"], f.spec, H, g0=f.g0, pi=f.pi)
        rows += [dict(lender=key, h=h, carry=car[h - 1], projected_book=tot[h - 1],
                      carry_share_of_projected=car[h - 1] / tot[h - 1]) for h in range(1, H + 1)]
        x = np.arange(1, H + 1)
        ax.bar(x, car / 1000, color=C[0], width=0.7, label="Carry: loans already made")
        ax.bar(x, (tot - car) / 1000, bottom=car / 1000, color=C[1], width=0.7,
               label="New: loans not yet made", edgecolor="white", linewidth=1)
        ax.set_title(v["name"])
        ax.set_xlabel("Quarters ahead of Q1 FY2027")
        ax.set_ylabel("Loan book (INR '000 crore)")
        for h in (1, 4, 8):
            ax.text(h, tot[h - 1] / 1000 * 1.01, f"{100 * car[h - 1] / tot[h - 1]:.0f}%",
                    ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig1_carry_new.png")
    pd.DataFrame(rows).to_csv(os.path.join(RES, "fig1_carry_projected.csv"), index=False)   # labels of Figure 1


# ---------------------------------------------------------------- Fig 2: identification
def fig2():
    e1 = pd.read_csv(os.path.join(RES, "exp1_identification.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    regs = ["smooth", "shock", "volatile"]
    cols = [("err_life_P1", "Structural kernel (P1)", C[0]), ("err_short_4q", "Shortcut A/D (4q)", C[1]),
            ("err_life_NP", "Non-parametric (full history)", C[6])]
    w = 0.25
    for k, (col, lab, c) in enumerate(cols):
        data = [e1[e1.regime == r][col].values for r in regs]
        pos = np.arange(3) + (k - 1) * w
        bp = ax.boxplot(data, positions=pos, widths=0.2, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, linewidth=1.2), whiskerprops=dict(color=c),
                        capprops=dict(color=c), boxprops=dict(facecolor=c, edgecolor=c, alpha=0.85))
        bp["boxes"][0].set_label(lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(regs)
    ax.set_ylabel("Error in portfolio life (%)")
    ax.set_title("Recovering portfolio life (600 lenders)")
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[1]
    ax.scatter(100 * e1.prop2_pred, e1.err_short_4q, s=9, color=C[0], alpha=0.55, edgecolor="none")
    lim = [min(100 * e1.prop2_pred.min(), e1.err_short_4q.min()) - 2, max(100 * e1.prop2_pred.max(), e1.err_short_4q.max()) + 2]
    ax.plot(lim, lim, ls="--", color=INK2, lw=1, label="45° line")
    b = np.polyfit(100 * e1.prop2_pred, e1.err_short_4q, 1)
    ax.plot(lim, np.polyval(b, lim), color=C[1], lw=2, label=f"OLS slope {b[0]:.2f}")
    ax.set_xlabel("Bias predicted by Proposition 2 (%)")
    ax.set_ylabel("Observed shortcut error (%)")
    ax.set_title(f"Shortcut bias follows growth (r = {STATS['exp1']['prop2_corr']:.2f})")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig2_identification.png")


# ---------------------------------------------------------------- Fig 3: accuracy by horizon
LAB = {"H|GBM-D": "Kernel-ML hybrid", "K|GBM-D": "Kernel-ML", "Combo": "Combination",
       "GBM-AK": "GBM + kernel features", "GBM-A": "GBM on AUM", "MLP-A": "MLP on AUM",
       "ARIMA": "ARIMA", "ETS": "ETS", "H|SN": "Kernel hybrid, naive D", "ADL|GBM-D": "ADL fed GBM-D",
       "GBM-A|GBM-D": "GBM fed GBM-D", "RW": "Random walk", "H": "Kernel hybrid", "K": "Kernel",
       "ADL": "ADL", "Drift": "Drift"}


def fig3():
    t = pd.read_csv(os.path.join(RES, "tables", "table_exp2_accuracy.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    sets = {"forecast": ["Combo", "H|GBM-D", "GBM-AK", "GBM-A", "H|SN", "ARIMA", "RW"],
            "known": ["H", "K", "ADL", "GBM-AK", "GBM-A", "ARIMA", "RW"]}
    titles = {"forecast": "Future disbursal forecast (realistic)", "known": "Future disbursal known (plan)"}
    colmap = {"Combo": C[6], "H|GBM-D": C[0], "H": C[0], "K": C[2], "GBM-AK": C[3], "GBM-A": C[1],
              "H|SN": C[2], "ARIMA": C[4], "RW": "#9b9a95", "ADL": C[5]}
    for ax, setting in zip(axes, ["forecast", "known"]):
        for m in sets[setting]:
            r = t[(t.setting == setting) & (t.method == m)]
            if r.empty:
                continue
            y = [r[f"MAPE h={h}"].values[0] for h in (1, 2, 4)]
            ax.plot([1, 2, 4], y, marker="o", ms=4, color=colmap[m], label=LAB[m])
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("Horizon (quarters)")
        ax.set_ylabel("MAPE (%, log scale)")
        ax.set_title(titles[setting])
        ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig3_accuracy.png")


# ---------------------------------------------------------------- Fig 4: carry share and gains
def fig4():
    p = pd.read_csv(os.path.join(RES, "exp2_carry_vs_gap.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for ax, h in zip(axes, (1, 2, 4)):
        q = p[p.h == h].copy()
        q["bin"] = pd.qcut(q.cs, 3, labels=["low", "mid", "high"])
        g = q.groupby("bin", observed=True)[["H|GBM-D", "GBM-A", "ARIMA"]].mean()
        x = np.arange(3)
        for k, (m, c) in enumerate([("H|GBM-D", C[0]), ("GBM-A", C[1]), ("ARIMA", C[4])]):
            ax.bar(x + (k - 1) * 0.26, g[m].values, width=0.24, color=c, label=LAB[m])
        cs = q.groupby("bin", observed=True).cs.mean().values
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\n({100 * c:.0f}%)" for lab, c in zip(["low", "mid", "high"], cs)])
        ax.set_title(f"h = {h}")
        ax.set_xlabel("Carry share of the book (tercile)")
        if h == 1:
            ax.set_ylabel("MAPE (%)")
    axes[0].legend(fontsize=6.5, loc="upper right")
    save(fig, "fig4_carry_gain.png")


# ---------------------------------------------------------------- Fig 5: intervals
def fig5():
    it = pd.read_csv(os.path.join(RES, "tables", "table_exp2_intervals.csv"))
    it = it[(it.method == "H|GBM-D") & (it.alpha == 0.2)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    groups = ["smooth", "shock", "volatile"]
    for k, (kind, c) in enumerate([("standard", C[1]), ("kernel", C[0])]):
        for ax, metric, ylab in [(axes[0], "coverage", "Empirical coverage (nominal 80%)"),
                                 (axes[1], "width", "Mean interval width (% of book)")]:
            vals = [it[(it.kind == kind) & (it.group == g_) & (it.h == 4)][metric].values[0] for g_ in groups]
            ax.bar(np.arange(3) + (k - 0.5) * 0.36, np.array(vals) * (100 if metric == "coverage" else 1),
                   width=0.34, color=c, label={"standard": "standard split conformal", "kernel": "kernel-scaled conformal"}[kind])
            ax.set_xticks(range(3))
            ax.set_xticklabels(groups)
            ax.set_ylabel(ylab)
    axes[0].axhline(80, color=INK2, ls="--", lw=1)
    axes[0].set_ylim(50, 100)
    axes[0].set_title("Coverage by disbursal regime, h = 4")
    axes[1].set_title("Width by disbursal regime, h = 4")
    axes[0].legend(fontsize=7, loc="lower left")
    save(fig, "fig5_intervals.png")


# ---------------------------------------------------------------- Fig 6: real fits and kernels
def fig6():
    data = load()
    fp = pd.read_csv(os.path.join(RES, "real_fitted.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for col, key in enumerate(["CAGL", "Chola"]):
        v = data[key]
        d = fp[fp.lender == key]
        ax = axes[0, col]
        ax.axvspan(8 - 1 / 3, 10 - 1 / 3, color="#eeede9", lw=0)
        ax.plot(d.t, d.A / 1000, color=INK, lw=1.6, label="Reported loan book")
        ax.plot(d.t, d.fitted / 1000, color=C[2], lw=1.8, ls="--", label="Fitted (selected kernel)")
        ax.set_xticks(d.t[::4])
        ax.set_xticklabels(d.quarter[::4], rotation=45, fontsize=7)
        ax.set_ylabel("INR '000 crore")
        ax.set_title(v["name"])
        ax.text(10.0, ax.get_ylim()[0] + 0.03 * np.diff(ax.get_ylim())[0], "moratorium", fontsize=6.5, color=INK2)
        ax.legend(fontsize=7, loc="upper left")
        ax = axes[1, col]
        fam = "P1v" if key == "CAGL" else "P2"
        f = fit_kernel(v["D"], v["A"], fam, events=v["events"], n_best=6, n_random=4, rng=np.random.default_rng(11))
        j = np.arange(25)
        if fam == "P1v":
            for coh, c, lab in [(1, C[0], "loans made Q1 FY19"), (33, C[1], "loans made Q1 FY27")]:
                ax.plot(j, quarterly_kernel(f.theta, fam, 24, cohort=coh, c_mid=f.spec.c_mid), color=c,
                        marker="o", ms=3, label=lab)
        else:
            ax.plot(j, quarterly_kernel(f.theta, fam, 24), color=C[0], marker="o", ms=3, label="all loans")
        ax.set_xlabel("Quarters since disbursal (j)")
        ax.set_ylabel("$k_j$ (share still outstanding)")
        ax.set_title("Estimated run-off kernel")
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig6_real_fit.png")


# ---------------------------------------------------------------- Fig 7: real rolling accuracy
def fig7():
    r = pd.read_csv(os.path.join(RES, "real_forecasts.csv"))
    r = r[~r.method.str.contains(r"\[") | r.method.str.contains(rf"\[{CS}\]")].copy()
    r["method"] = r.method.str.replace(rf"\[{CS}\]", "", regex=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ms = [("Combo", C[6]), ("H|GBM-D", C[0]), ("GBM-AK", C[3]), ("GBM-A", C[1]), ("ARIMA", C[4]), ("RW", "#9b9a95")]
    for ax, key in zip(axes, ["CAGL", "Chola"]):
        for m, c in ms:
            y = [r[(r.lender == key) & (r.setting == "forecast") & (r.method == m) & (r.h == h)].ape.mean() for h in (1, 2, 4)]
            ax.plot([1, 2, 4], y, marker="o", ms=4, color=c, label=LAB[m])
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel("Horizon (quarters)")
        ax.set_ylabel("MAPE (%)")
        ax.set_title({"CAGL": "CreditAccess Grameen", "Chola": "Cholamandalam"}[key] + ", disbursal forecast")
    axes[0].legend(fontsize=6.5, loc="upper left")
    save(fig, "fig7_real_accuracy.png")




# ---------------------------------------------------------------- Fig 8: framework diagram
def fig8():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, title, body, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="white", ec=c, lw=1.6))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))

    box(1, 25, 19, 18, "Public disclosures", "quarterly disbursal $D_t$\nquarter-end book $A_t$\nknown events\n(moratorium,\nacquisition)", C[0])
    box(26, 25, 21, 18, "Run-off kernel", "families P1, P2, P1v\nNLS on log book,\nmultistart, BIC choice\nblock bootstrap", C[2])
    box(53, 30, 21, 13, "Carry $C_{T,h}$", "book from loans\nalready made\n(known at origin T)", C[2])
    box(53, 9, 21, 15, "Origination", "kernel-weighted\nfuture disbursal;\nGBM-D trained across\nlenders forecasts $D$", C[1])
    box(79, 25, 20, 18, "AUM forecast", "carry + origination\n+ AR(1) residual\ncombination with\nGBM-AK / ARIMA", C[6])
    box(79, 2, 20, 17, "Uncertainty", "split conformal,\nscale $(1-c_{T,h})\\,s_D + s_0$", C[4])
    box(26, 2, 21, 17, "Decision outputs", "portfolio life, carry share,\nmaturity profile,\nrequired disbursal\nfor a growth target", C[3])
    arrow(20.5, 34, 25.5, 34); arrow(47.5, 37, 52.5, 37); arrow(47.5, 30, 52.5, 18)
    arrow(74.5, 36, 78.5, 35); arrow(74.5, 16, 78.5, 29); arrow(89, 24.5, 89, 19.5); arrow(36.5, 24.5, 36.5, 19.5)
    save(fig, "fig8_framework.png")


if __name__ == "__main__":
    for fn in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"]:
        globals()[fn]()
        print("done", fn)
