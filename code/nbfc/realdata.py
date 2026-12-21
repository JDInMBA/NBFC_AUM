"""Real-lender data and known events (harmonised as in Section 3 of the paper)."""
import numpy as np, pandas as pd, os
from .kernel import Events
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "real_quarterly.csv")
# Calendar time in quarters: end of Q1 FY19 (30 Jun 2018) = 1.
# RBI moratorium 1 Mar 2020 - 31 Aug 2020: Q4 FY20 ends at t = 8, so 1 Mar = 8 - 1/3.
MORAT = (8 - 1 / 3, 10 - 1 / 3)
LENDERS = {
    "CAGL": dict(name="CreditAccess Grameen", d="cagl_disbursal", a="cagl_book",
                 events=lambda: Events(morat=MORAT, pi=None, acq=(8, 2100.0))),
    "Chola": dict(name="Cholamandalam", d="chola_disbursal", a="chola_book",
                  events=lambda: Events(morat=MORAT, pi=0.75, acq=None)),
}
def load():
    df = pd.read_csv(DATA)
    out = {}
    for k, v in LENDERS.items():
        out[k] = dict(name=v["name"], D=df[v["d"]].to_numpy(float), A=df[v["a"]].to_numpy(float),
                      events=v["events"](), quarters=df["quarter"].tolist())
    return out
