"""Seasonal calibration for the simulator, using only data available at the first
real-data forecast origin.

The real-data forecasts start at origin 16 (Q4 FY2022). To keep the evaluation window out
of the simulator, the seasonal amplitude is estimated on quarters 1-16 only
(Q1 FY2019 - Q4 FY2022), from an OLS regression of log disbursal on a linear trend and
fiscal-quarter dummies. The two national-lockdown quarters (Q1 FY2021, Q1 FY2022) are
excluded because a single collapse in lending would otherwise dominate a 16-quarter
quarter-dummy estimate.

Only the AMPLITUDE (Euclidean norm of the mean-zero seasonal vector) is carried into the
simulator, as the upper bound of a uniform draw. The SHAPE of each simulated lender's
seasonality is a random direction, so no lender's seasonal pattern is copied.

Run:  python calibrate_seasonality.py      (prints the constant used in nbfc/simulate.py)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "real_quarterly.csv")
FIRST_ORIGIN = 16            # 1-indexed quarter of the first real-data forecast origin
LOCKDOWN = (9, 13)           # 1-indexed: Q1 FY2021, Q1 FY2022


def seasonal_vector(D, quarters):
    """Mean-zero fiscal-quarter effects of log D over the given 1-indexed quarters."""
    t = np.asarray(quarters, float)
    q = (np.asarray(quarters) - 1) % 4
    y = np.log(np.asarray(D, float)[np.asarray(quarters) - 1])
    X = np.column_stack([np.ones(len(t)), t] + [(q == k).astype(float) for k in (1, 2, 3)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s = np.r_[0.0, b[2:]]
    return s - s.mean()


def calibrate():
    d = pd.read_csv(DATA)
    window = [t for t in range(1, FIRST_ORIGIN + 1) if t not in LOCKDOWN]
    out = {}
    for name, col in (("CAGL", "cagl_disbursal"), ("Chola", "chola_disbursal")):
        s = seasonal_vector(d[col].to_numpy(float), window)
        out[name] = dict(vector=s, amplitude=float(np.linalg.norm(s)))
    return out, max(v["amplitude"] for v in out.values())


if __name__ == "__main__":
    res, amp_max = calibrate()
    for k, v in res.items():
        print(f"{k:6s} seasonal effects {np.round(v['vector'], 2)}  amplitude {v['amplitude']:.3f}")
    print(f"SEAS_AMP_MAX = {amp_max:.3f}")
    import json
    out = os.path.join(HERE, "..", "results", "seasonal_calibration.json")
    json.dump({"window": "Q1 FY2019-Q4 FY2022 excluding Q1 FY2021 and Q1 FY2022",
               "first_origin": FIRST_ORIGIN, "seas_amp_max": round(amp_max, 3),
               **{k: {"amplitude": round(v["amplitude"], 3), "vector": [round(x, 3) for x in v["vector"]]}
                  for k, v in res.items()}}, open(out, "w"), indent=1)
    print("wrote", out)
