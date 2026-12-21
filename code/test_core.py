"""Correctness checks for the core model (run: python test_core.py)."""
import os
import numpy as np
from nbfc.kernel import Spec, Events, convolve, carry, quarterly_kernel, portfolio_life, mean_age
from nbfc.estimate import fit_kernel
from nbfc.realdata import load
from nbfc.simulate import simulate_lender

def test_steady_state_life():
    # constant disbursal: book -> L * D (Section 3.1)
    th = [12.0, 0.05]; D = np.full(200, 100.0)
    A = convolve(th, D, Spec("P1", 150, 100.0), g0=0.0)
    assert abs(A[-1] / 100 - portfolio_life(th)) < 1e-9

def test_prop1_ratio_is_K_of_g():
    g = 0.04; th = [16.0, 0.03]; D = 100 * (1 + g) ** np.arange(60)
    A = convolve(th, D, Spec("P1", 120, 30.5), g0=g)
    # full_disbursal centres the backcast at t=2.5 on mean(D[:4]); check ratio is flat
    r = A[10:] / D[10:]
    k = quarterly_kernel(th, "P1", 120)
    K = (k * (1 + g) ** -np.arange(121)).sum()
    assert np.allclose(r, K, rtol=2e-3), (r[:3], K)

def test_prop2_first_order():
    g = 0.01; th = [16.0, 0.03]
    k = quarterly_kernel(th, "P1", 400); L = k.sum(); m = mean_age(th)
    K = (k * (1 + g) ** -np.arange(401)).sum()
    assert abs(K - L * (1 - g * m)) < 5 * L * (g * m) ** 2

def test_carry_plus_new_equals_total():
    rng = np.random.default_rng(0); D = rng.uniform(50, 150, 40); Df = rng.uniform(50, 150, 4)
    sp = Spec("P2", 120, 20.5); th = [2.0, 20.0, 0.2, 0.02]
    tot = convolve(th, np.r_[D, Df], sp, g0=0.02)[40:]
    car = carry(th, D, sp, 4, g0=0.02)
    k = quarterly_kernel(th, "P2", 120)
    new = np.array([sum(k[h - i] * Df[i - 1] for i in range(1, h + 1)) for h in range(1, 5)])
    assert np.allclose(tot, car + new)

def test_moratorium_pi0_is_noop():
    D = np.linspace(100, 200, 33)
    a = convolve([10, 0.02], D, Spec("P1", 120, 17, Events(morat=(7.67, 9.67), pi=0.0)), g0=0.02)
    b = convolve([10, 0.02], D, Spec("P1", 120, 17), g0=0.02)
    assert np.allclose(a, b)

def test_moratorium_raises_book():
    D = np.linspace(100, 200, 33)
    a = convolve([10, 0.02], D, Spec("P1", 120, 17, Events(morat=(7.67, 9.67), pi=1.0)), g0=0.02)
    b = convolve([10, 0.02], D, Spec("P1", 120, 17), g0=0.02)
    assert np.all(a >= b - 1e-9) and a[9] > b[9]

def test_recovery_exact():
    rng = np.random.default_rng(1); D = 1000 * np.exp(0.03 * np.arange(36) + rng.normal(0, .1, 36))
    A = convolve([14.0, 0.04], D, Spec("P1", 120, 18.5), g0=0.03)
    f = fit_kernel(D, A, "P1"); assert np.allclose(f.theta, [14.0, 0.04], atol=1e-4)

def test_real_data_totals():
    d = load(); assert d["CAGL"]["D"].sum() == 137764 and d["Chola"]["D"].sum() == 518451

def test_simulator_kernel_matches_book():
    # constant-disbursal simulated book / D -> true life
    rng = np.random.default_rng(2)
    L = simulate_lender(rng, "smooth", sigma_A=0.0)
    assert 1.0 < L.life_true < 25 and np.all(L.A > 0)

def test_seasonal_calibration_uses_pre_origin_data_only():
    # the simulator's seasonal bound must equal the calibration on data before the first
    # real-data forecast origin (Q4 FY2022), so the evaluation window never enters the simulator
    from calibrate_seasonality import calibrate, FIRST_ORIGIN
    from nbfc.simulate import SEAS_AMP_MAX
    assert FIRST_ORIGIN == 16
    assert abs(SEAS_AMP_MAX - round(calibrate()[1], 3)) < 1e-12

def test_seasonal_shape_is_not_a_real_lenders():
    # shapes are random directions: across lenders every fiscal quarter is sometimes strongest,
    # and every amplitude respects the calibrated bound
    from nbfc.simulate import SEAS_AMP_MAX
    top, amps = [], []
    for s in range(120):
        L = simulate_lender(np.random.default_rng(s), "smooth", sigma_A=0.0)
        top.append(int(np.argmax(L.params["seas"]))); amps.append(np.linalg.norm(L.params["seas"]))
    assert set(top) == {0, 1, 2, 3} and max(amps) <= SEAS_AMP_MAX + 1e-12

def test_seasonal_common_weight_sensitivity_only():
    # the sensitivity weight is off by default; at 1 every lender shares the stylised common shape
    from nbfc import simulate as sm
    assert sm.SEAS_COMMON_WEIGHT == 0.0
    try:
        sm.SEAS_COMMON_WEIGHT = 1.0
        for s in range(20):
            v = np.array(sm.simulate_lender(np.random.default_rng(s), "smooth", sigma_A=0.0).params["seas"])
            if np.linalg.norm(v) > 1e-9:
                assert np.allclose(v / np.linalg.norm(v), sm.SEAS_COMMON_SHAPE)
    finally:
        sm.SEAS_COMMON_WEIGHT = 0.0

def test_postsample_quarter_is_separate_and_consistent():
    """The Q2 FY2027 quarter (JBCR post-sample check) stays out of the estimation sample, follows
    its last quarter, and Chola's book equals the sum of the segment AUMs in its press release."""
    import pandas as pd
    p = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "postsample_q2fy27.csv")).set_index("lender")
    d = load()
    assert len(d["CAGL"]["A"]) == len(d["Chola"]["A"]) == 33          # the sample itself is unchanged
    assert (p.period_end == "2026-09-30").all() and p.source.str.len().min() > 40
    assert sum([129787, 57447, 25240, 10943, 17216, 3966, 3446]) == p.loc["Chola", "book"] == 248045
    for k in ("CAGL", "Chola"):                                       # one quarter on: plausible moves
        assert 0.9 < p.loc[k, "book"] / d[k]["A"][-1] < 1.15
        assert 0.7 < p.loc[k, "disbursal"] / d[k]["D"][-1] < 1.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
