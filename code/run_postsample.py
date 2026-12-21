"""Post-sample check: one quarter the study never saw.

The sample ends at Q1 FY2027 (June 2026). Both lenders reported Q2 FY2027 (September 2026)
after the analysis was frozen (data/postsample_q2fy27.csv, with sources). This script makes
the one-quarter forecast from origin Q1 FY2027 (T = 33) with exactly the rolling-origin
procedure of run_real.py (same kernel fits, same simulation-trained global models, same
methods; it calls run_real's own functions) and scores it against the reported Q2 FY2027
book. Nothing is re-estimated on, or tuned to, the new quarter.

    python run_postsample.py          # writes results/postsample.csv, postsample_summary.csv
    python run_postsample.py verify   # first re-derives origins 16..32 and checks they equal
                                      # results/real_forecasts.csv (same models, same procedure)

Needs results/models.pkl (written by run_forecast_stage2.py; override with NBFC_MODELS).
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
import run_real
from nbfc.realdata import load
from run_forecast_stage2 import CS as CANDIDATES, select_fit

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
NEW = os.path.join(ROOT, "data", "postsample_q2fy27.csv")
ORIGIN = 33                                        # Q1 FY2027, the last quarter of the sample
CS = json.load(open(os.path.join(RES, "intext_stats.json")))["exp2_cs_choice"]["chosen"]


def extended():
    """The 33-quarter sample with the post-sample quarter appended (events unchanged)."""
    d, new = load(), pd.read_csv(NEW).set_index("lender")
    for k in ("CAGL", "Chola"):
        d[k] = dict(d[k], D=np.append(d[k]["D"], float(new.loc[k, "disbursal"])),
                    A=np.append(d[k]["A"], float(new.loc[k, "book"])))
    return d


def _origin_ext(key):
    run_real.load = extended                       # same function, one more quarter of data
    return run_real._origin((key, ORIGIN))


def rename(df):
    """Keep the pre-specified candidate set and drop its suffix, as compute_stats.py does."""
    df = df[~df.method.str.contains(r"\[") | df.method.str.contains(rf"\[{CS}\]")].copy()
    df["method"] = df.method.str.replace(rf"\[{CS}\]", "", regex=True)
    return df


def verify(models):
    jobs = [(k, T) for k in ("CAGL", "Chola") for T in range(16, 33)]
    with Pool(4) as p:
        recs = p.map(run_real._origin, jobs)
    got = pd.DataFrame(run_real.forecast_records(recs, models, n=33)[0])
    ref = pd.read_csv(os.path.join(RES, "real_forecasts.csv"))
    keys = ["lender", "T", "h", "method", "setting"]
    m = ref.merge(got, on=keys, suffixes=("_ref", "_new"), how="outer", indicator=True)
    assert (m["_merge"] == "both").all(), m[m["_merge"] != "both"][keys]
    dev = np.max(np.abs(m.fc_new / m.fc_ref - 1))
    assert dev < 1e-9, dev
    print(f"verify: {len(m)} rolling-origin forecasts reproduced (max relative deviation {dev:.1e})")


def main():
    with open(os.environ.get("NBFC_MODELS") or os.path.join(RES, "models.pkl"), "rb") as fh:
        models = pickle.load(fh)
    if "verify" in sys.argv[1:]:
        verify(models)
    recs = [_origin_ext(k) for k in ("CAGL", "Chola")]
    rows, dfc = run_real.forecast_records(recs, models, n=ORIGIN + 1)
    full = pd.DataFrame(rows)
    df = rename(full)
    df = df[df.h == 1][["lender", "setting", "method", "fc", "actual"]].reset_index(drop=True)
    df["error_pct"] = 100 * (df.fc / df.actual - 1)
    df.to_csv(os.path.join(RES, "postsample.csv"), index=False)
    new = pd.read_csv(NEW).set_index("lender")
    err = lambda k, m, st: float(df[(df.lender == k) & (df.method == m) & (df.setting == st)].error_pct.iloc[0])
    srows = []
    for rec in recs:
        k = rec["key"]
        hy = full[(full.lender == k) & (full.h == 1) & (full.method == f"H|GBM-D[{CS}]")].iloc[0]
        carry = hy[f"cshare_{CS}"] * hy.fc            # carry of the June book into September (run_real definition)
        srows.append(dict(lender=k, family=select_fit(rec["fits"], CANDIDATES[CS]).family,
                          book_origin=float(rec["A_hist"][-1]), book_actual=float(new.loc[k, "book"]),
                          disb_actual=float(new.loc[k, "disbursal"]), disb_gbm_d=float(dfc[(k, ORIGIN)][0]),
                          disb_seasonal_naive=float(rec["D_sn"][0]), carry=carry,
                          carry_share_of_origin_book=carry / rec["A_hist"][-1],
                          carry_share_of_actual_book=carry / float(new.loc[k, "book"]),
                          hybrid_err_gbm_d=err(k, "H|GBM-D", "forecast"), hybrid_err_known=err(k, "H", "known")))
    sm = pd.DataFrame(srows)
    sm["disb_gbm_d_err_pct"] = 100 * (sm.disb_gbm_d / sm.disb_actual - 1)
    sm["disb_sn_err_pct"] = 100 * (sm.disb_seasonal_naive / sm.disb_actual - 1)
    sm["disb_yoy_pct"] = [100 * (sm.disb_actual[i] / rec["D_hist"][-4] - 1) for i, rec in enumerate(recs)]   # vs Q2 FY2026
    sm["hybrid_shift_pp"] = sm.hybrid_err_known - sm.hybrid_err_gbm_d   # book-level effect of the disbursal miss
    sm.to_csv(os.path.join(RES, "postsample_summary.csv"), index=False)
    pd.set_option("display.width", 160)
    print(sm.round(3).T.to_string())
    print(df.pivot_table(index=["setting", "method"], columns="lender", values="error_pct").round(2).to_string())


if __name__ == "__main__":
    main()
