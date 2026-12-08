"""Closed forms of the paper against brute force and against small exact SDPs."""
import numpy as np
import pytest

from kkt_pep import closed_forms as cf
from kkt_pep.problems import ActuatorRinging, AnisotropicTuning, FirstStepAmplification, HorizonSensitivity


def test_delay_line_factor():
    assert cf.c(1, 0.7, s_over_q=2.0) == 2.0                       # c_1 = s/q
    assert cf.c(5, 1.0) == 5                                       # c_N = N for L_A = 1, s = q
    assert cf.c(4, 0.9) == pytest.approx(sum(0.81 ** j for j in range(4)))


def test_theorem_2_values_quoted_in_the_paper():
    assert cf.first_step_amplification(1, 0.9) == pytest.approx(0.81)
    assert cf.first_step_amplification(4, 1.0) == pytest.approx(1.25)
    assert cf.first_step_amplification(16, 1.0) == pytest.approx(2.705, abs=1e-3)
    crossing = next(N for N in range(1, 30) if cf.first_step_amplification(N, 0.9) > 1)
    assert crossing == 7


def test_tau_star_maximizes_eq_24():
    for N, M, L_A in [(1, 2, 1.0), (4, 16, 1.0), (2, 9, 0.9), (3, 5, 1.2)]:
        cN, cM = cf.c(N, L_A), cf.c(M, L_A)
        tau = np.linspace(1e-6, 2.0, 400_001)
        brute = (L_A ** 2 * tau * (cM - cN) ** 2 / ((1 + tau * cM) ** 2 * (1 + tau * cN) ** 2)).max()
        assert cf.horizon_sensitivity(N, M, L_A) == pytest.approx(brute, rel=1e-8)
        assert cf.horizon_tau_star(cN, cM) < 1 / (3 * cN)


def test_proposition_2_bounds_are_ordered():
    for N in (1, 2, 8, 100):
        for mu, L in [(1.0, 2.0), (1.0, 10.0), (2.0, 10.0)]:
            assert cf.anisotropic_delay_line(N, mu, L) <= cf.anisotropic_upper_bound(mu, L) + 1e-12
    assert cf.anisotropic_delay_line(1, 1.0, 10.0) == pytest.approx(1.125)
    assert cf.anisotropic_upper_bound(1.0, 10.0) == pytest.approx(2.25)


@pytest.mark.parametrize("N, L_A, L_B, q, r, s", [
    (1, 0.9, 1.0, 1, 1, 1), (2, 1.0, 1.0, 1, 1, 1), (3, 0.9, 0.5, 1, 1, 1),
    (3, 1.0, 1.0, 2.0, 0.5, 1.0), (2, 1.1, 0.7, 1.0, 1.0, 0.0),
])
def test_theorem_2_equals_sdp(N, L_A, L_B, q, r, s):
    wc = FirstStepAmplification(N=N, L_A=L_A, L_B=L_B, q=q, r=r, s=s).solve()
    assert wc.value == pytest.approx(cf.first_step_amplification(N, L_A, L_B, q, r, s), rel=1e-5)
    assert wc.verified == pytest.approx(wc.value, rel=2e-5)


@pytest.mark.parametrize("N, M, L_A", [(1, 2, 1.0), (2, 4, 0.9), (2, 5, 1.0)])
def test_theorem_3_equals_sdp(N, M, L_A):
    wc = HorizonSensitivity(N=N, M=M, L_A=L_A, L_B=1.0).solve()
    assert wc.value == pytest.approx(cf.horizon_sensitivity(N, M, L_A), rel=1e-5)


@pytest.mark.parametrize("N, kappa", [(1, 5.0), (2, 10.0), (3, 2.0)])
def test_proposition_2_brackets_sdp(N, kappa):
    wc = AnisotropicTuning(N=N, L_Q=kappa).solve()
    lower, upper = cf.anisotropic_delay_line(N, 1.0, kappa), cf.anisotropic_upper_bound(1.0, kappa)
    assert lower - 1e-6 <= wc.value <= upper + 1e-6
    if N == 1:
        assert wc.value == pytest.approx(lower, rel=1e-5)          # (20) is exact at N = 1


def test_isotropic_tuning_never_adds_energy():
    assert AnisotropicTuning(N=3, L_Q=4.0, mu_Q=4.0).solve().value == pytest.approx(0.0, abs=1e-6)


def test_reconstruction_without_rank_gap():
    """Ringing at N = 12: the Gram spectrum decays smoothly, and the fixed cutoff 1e-5
    used to leave a 1e-4 gap; the adaptive cutoff brings it to the solver's accuracy
    (~1e-6 with MOSEK, ~5e-6 with Clarabel)."""
    wc = ActuatorRinging(N=12, L_A=0.9, L_B=1.0).solve()
    assert wc.verified <= wc.value + 1e-8
    assert wc.verified == pytest.approx(wc.value, rel=2e-5)
