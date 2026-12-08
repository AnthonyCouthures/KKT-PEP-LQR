"""Numbers quoted in the text of the paper, checked against the stored data
(data/) and, for a few, against fresh SDPs."""
import numpy as np
import pytest

from kkt_pep.data import load_summary, load_worst_case, sweep_dir
from kkt_pep.lqr import lqr_trajectory, quadratic_cost
from kkt_pep.problems import ActuatorRinging, AnisotropicTuning


def needs(sweep):
    return pytest.mark.skipif(not (sweep_dir(sweep) / "summary.csv").exists(), reason=f"no stored data for {sweep}")


def one(sweep, **params):
    rows = load_summary(sweep, **params)
    assert len(rows) == 1, (sweep, params)
    return rows[0]


# ----------------------------------------------------------------- Sec. IV-A
@needs("first_step")
def test_first_step_amplification():
    assert one("first_step", N=4, L_A=1.0)["value"] == pytest.approx(1.25, abs=1e-6)
    assert one("first_step", N=16, L_A=1.0)["value"] == pytest.approx(2.705, abs=5e-4)
    assert one("first_step", N=6, L_A=0.9)["value"] < 1 < one("first_step", N=7, L_A=0.9)["value"]


@needs("first_step")
def test_kernel_shift_realization_N4():
    """Sec. IV-A: u_0* = -0.373, then u_t* = 0; J_open = 3.78 -> J* = 3.39.
    (For t >= 2 the text says ||x_t||^2 = 0.577; the data give ||x_t|| = 0.577, i.e. ||x_t||^2 = 1/3.)"""
    wc = load_worst_case("first_step", N=4, L_A=1.0)
    lqr = wc.trajectories["lqr"]
    assert abs(lqr.u[0, 0]) == pytest.approx(0.373, abs=1e-3)
    np.testing.assert_allclose(lqr.u[1:], 0, atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(lqr.x[2:], axis=1), 0.577, atol=1e-3)
    assert quadratic_cost(wc.open_loop, np.zeros_like(lqr.u)) == pytest.approx(3.78, abs=5e-3)
    assert lqr.cost == pytest.approx(3.39, abs=5e-3)


@needs("first_step")
def test_fig3_values():
    """Fig. 3 caption (L_A = 0.95, N = 8): J* = 3.89 vs J_open = 4.66."""
    wc = load_worst_case("first_step", N=8, L_A=0.95)
    lqr = wc.trajectories["lqr"]
    assert np.linalg.norm(lqr.x[1]) == pytest.approx(1.14, abs=5e-3)
    assert lqr.cost == pytest.approx(3.89, abs=5e-3)
    assert quadratic_cost(wc.open_loop, np.zeros_like(lqr.u)) == pytest.approx(4.66, abs=5e-3)


# ----------------------------------------------------------------- Sec. IV-B
@needs("ringing")
def test_ringing_plateau_vs_scalar():
    """Multi-dimensional plants exceed the scalar ones by 2.3% at N = 4 up to 5.7% at N = 16 (13.14 vs 12.43)."""
    for N, excess in ((4, 0.023), (16, 0.057)):
        row = one("ringing", N=N, L_A=1.0, L_B=1.0)
        assert row["value"] / row["scalar"] - 1 == pytest.approx(excess, abs=1e-3)
    row = one("ringing", N=16, L_A=1.0, L_B=1.0)
    assert (row["value"], row["scalar"]) == (pytest.approx(13.14, abs=5e-3), pytest.approx(12.43, abs=5e-3))


@needs("ringing_vs_N")
def test_ringing_per_step():
    """The average per-step ringing stays between 0.82 and 0.88 for N <= 16 at L_A = 1."""
    per_step = [r["value"] / (r["N"] - 1) for r in load_summary("ringing_vs_N", L_A=1.0)]
    assert 0.815 <= min(per_step) and max(per_step) <= 0.88


def test_weak_actuator_rescaled():
    """N = 4, L_A = 1: a worst plant with ||B*|| = 0.41 gives 2.47; scaling B* to unit norm gives about 1.2.
    (The paper quotes 1.21; the value depends on which optimal plant the solver returns, here 1.20.)"""
    problem = ActuatorRinging(N=4, L_A=1.0, L_B=0.41)
    wc = problem.solve()
    assert wc.value == pytest.approx(2.47, abs=5e-3)
    assert np.linalg.norm(wc.plant.B, 2) == pytest.approx(0.41, abs=5e-3)
    B1 = wc.plant.B / np.linalg.norm(wc.plant.B, 2)
    u = lqr_trajectory(wc.plant.A, B1, wc.x0, 4).u
    assert np.sum(np.diff(u, axis=0) ** 2) / (wc.x0 @ wc.x0) == pytest.approx(1.21, abs=1.5e-2)


# ----------------------------------------------------------------- Sec. V-A
@needs("anisotropic")
def test_anisotropic_values():
    assert one("anisotropic", N=1, L_Q=10.0)["value"] == pytest.approx(1.125, abs=1e-5)
    for row in load_summary("anisotropic"):          # the SDP lies above (20) by at most 0.05
        assert -1e-6 <= row["value"] - row["delay_line_lower"] <= 0.05 + 1e-6
        assert row["value"] <= row["upper_bound"] + 1e-6


@pytest.mark.slow
def test_anisotropic_mu_2():
    """mu_Q = 2, L_Q = 10: the SDP grows from 0.552 at N = 1 to 0.792 at N = 8 (bound 0.842)."""
    assert AnisotropicTuning(N=1, L_Q=10.0, mu_Q=2.0).solve().value == pytest.approx(0.552, abs=1e-3)
    assert AnisotropicTuning(N=8, L_Q=10.0, mu_Q=2.0).solve().value == pytest.approx(0.792, abs=1e-3)


# ----------------------------------------------------------------- Sec. V-B
@needs("horizon")
def test_horizon_sensitivity():
    """1.595 at N = 4, M = 16 (L_A = 1), nearly six times the worst scalar plant (0.27)."""
    row = one("horizon", N=4, M=16, L_A=1.0)
    assert row["value"] == pytest.approx(1.595, abs=5e-4)
    assert row["scalar"] == pytest.approx(0.27, abs=5e-3)
    assert row["actuator_norm_b"] == pytest.approx(0.19, abs=5e-3)
    for r in load_summary("horizon"):                # Theorem 3 matches every SDP point
        assert r["value"] == pytest.approx(r["theorem_3"], rel=1e-4)
