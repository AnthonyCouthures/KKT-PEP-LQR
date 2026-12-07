"""Analytical results of the paper (Stage 2 of Fig. 1), for isotropic weights
Q = q I, R = r I, S = s I. Each function names the equation it implements.
"""
from __future__ import annotations

import numpy as np


def c(N: int, L_A: float, s_over_q: float = 1.0) -> float:
    """Delay-line cost-to-go factor, Eq. (16):

        c_N(L_A, s/q) = sum_{j=0}^{N-2} L_A^{2j} + (s/q) L_A^{2(N-1)},

    so c_1 = s/q, and c_N = sum_{j<N} L_A^{2j} (= N when L_A = 1) when s = q.
    """
    if N < 1:
        raise ValueError("N >= 1")
    return sum(L_A ** (2 * j) for j in range(N - 1)) + s_over_q * L_A ** (2 * (N - 1))


# ----------------------------------------------------------------- Sec. IV-A
def first_step_amplification(N: int, L_A: float, L_B: float = 1.0, q: float = 1.0, r: float = 1.0,
                             s: float = 1.0) -> float:
    """Theorem 2: sup ||x_1||^2 / ||x_0||^2 over A in L_{L_A}, B in L_{L_B}, all dimensions.

    N = 1 gives L_A^2. For N >= 2, with c = c_N(L_A, s/q) and k = (q/r) L_B^2:

        L_A^2 (c + 1)(k (c + 1) + 4) / (4 (k c + c + 1)).
    """
    if N == 1:
        return L_A ** 2
    cN, k = c(N, L_A, s / q), q / r * L_B ** 2
    return L_A ** 2 * (cN + 1) * (k * (cN + 1) + 4) / (4 * (k * cN + cN + 1))


# ----------------------------------------------------------------- Sec. V-A
def anisotropic_upper_bound(mu_Q: float, L_Q: float) -> float:
    """Proposition 2, Eq. (19): horizon-independent bound (L_Q - mu_Q)^2 / (4 (mu_Q L_Q - 1)).

    Valid for 1 <= mu_Q <= L_Q; it equals (kappa_Q - 1)/4 at mu_Q = 1 and 0 for isotropic tuning.
    """
    if mu_Q == L_Q:
        return 0.0
    return (L_Q - mu_Q) ** 2 / (4 * (mu_Q * L_Q - 1))


def anisotropic_delay_line(N: int, mu_Q: float, L_Q: float, L_B: float = 1.0, r: float = 1.0) -> float:
    """Proposition 2, Eq. (20): relative energy increase of the delay-line realization (L_A = 1).

        (L_Q - mu_Q)^2 / (4 (mu_Q L_Q - 1 + r / (N L_B^2) (mu_Q + L_Q - 2)))

    a lower bound on the worst case, exact at N = 1, equal to (kappa_Q - 1)/4 * N/(N+1)
    when mu_Q = L_B = r = 1.
    """
    if mu_Q == L_Q:
        return 0.0
    return (L_Q - mu_Q) ** 2 / (4 * (mu_Q * L_Q - 1 + r / (N * L_B ** 2) * (mu_Q + L_Q - 2)))


# ----------------------------------------------------------------- Sec. V-B
def horizon_tau_star(c_N: float, c_M: float) -> float:
    """Theorem 3: the maximizer tau* of Eq. (24), always below 1 / (3 c_N)."""
    return float((np.sqrt((c_M + c_N) ** 2 + 12 * c_M * c_N) - (c_M + c_N)) / (6 * c_M * c_N))


def horizon_sensitivity(N: int, M: int, L_A: float, q: float = 1.0, r: float = 1.0, s: float = 1.0) -> float:
    """Theorem 3, Eqs. (24)-(25): sup ||u_0^(N) - u_0^(M)||^2 / ||x_0||^2 for N < M,

        phi(N, M) = (q/r) max_{tau >= 0} L_A^2 tau (c_M - c_N)^2 / ((1 + tau c_M)^2 (1 + tau c_N)^2),

    tight over A in L_{L_A}, B in L_{L_B} as soon as L_B >= sqrt((r/q) tau*) (see horizon_actuator_norm).
    """
    if not N < M:
        raise ValueError("N < M")
    cN, cM = c(N, L_A, s / q), c(M, L_A, s / q)
    tau = horizon_tau_star(cN, cM)
    return float(q / r * L_A ** 2 * tau * (cM - cN) ** 2 / ((1 + tau * cM) ** 2 * (1 + tau * cN) ** 2))


def horizon_actuator_norm(N: int, M: int, L_A: float, q: float = 1.0, r: float = 1.0, s: float = 1.0) -> float:
    """Theorem 3: actuator norm b = sqrt((r/q) tau*) of the delay-line realization (22)."""
    tau = horizon_tau_star(c(N, L_A, s / q), c(M, L_A, s / q))
    return float(np.sqrt(r / q * tau))
