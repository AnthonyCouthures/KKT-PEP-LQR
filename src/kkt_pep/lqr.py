"""Plain finite-horizon LQR on a given plant: Riccati recursion (3) and simulation.

Used to check every worst case found by the SDP (the reconstructed plant is
simulated with the standard Riccati gains) and to compute scalar baselines.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

Weight = float | np.ndarray


def as_matrix(W: Weight, n: int) -> np.ndarray:
    """A number w means w I_n."""
    return float(W) * np.eye(n) if np.isscalar(W) else np.asarray(W, dtype=float)


@dataclass
class LQRTrajectory:
    """Optimal trajectory: x (N+1, n), u (N, m), co-states p (N+1, n) of Eq. (4)."""

    x: np.ndarray
    u: np.ndarray
    p: np.ndarray

    @property
    def cost(self) -> float:
        """Optimal cost J*(x_0) = x_0^T p_0 (Sec. II-B)."""
        return float(self.x[0] @ self.p[0])


def riccati_gains(A: np.ndarray, B: np.ndarray, N: int, Q: Weight = 1.0, S: Weight = 1.0,
                  R: Weight = 1.0) -> list[np.ndarray]:
    """Gains K_0, ..., K_{N-1} of the backward Riccati recursion (3), u_t = K_t x_t."""
    n, m = B.shape
    Q, S, R = as_matrix(Q, n), as_matrix(S, n), as_matrix(R, m)
    P, K = S, [None] * N
    for t in reversed(range(N)):
        K[t] = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A + B @ K[t])
    return K


def lqr_trajectory(A: np.ndarray, B: np.ndarray, x0: np.ndarray, N: int, Q: Weight = 1.0,
                   S: Weight = 1.0, R: Weight = 1.0) -> LQRTrajectory:
    """Optimal LQR trajectory of horizon N from x0, with its co-states."""
    n = A.shape[0]
    K = riccati_gains(A, B, N, Q, S, R)
    x, u = [np.asarray(x0, dtype=float)], []
    for t in range(N):
        u.append(K[t] @ x[t])
        x.append(A @ x[t] + B @ u[t])
    Qm, Sm = as_matrix(Q, n), as_matrix(S, n)
    p = [Sm @ x[N]]                                   # (4d)
    for t in reversed(range(N)):
        p.insert(0, Qm @ x[t] + A.T @ p[0])           # (4c)
    return LQRTrajectory(np.array(x), np.array(u).reshape(N, B.shape[1]), np.array(p))


def open_loop(A: np.ndarray, x0: np.ndarray, N: int) -> np.ndarray:
    """States x_t = A^t x_0 without control, shape (N+1, n)."""
    x = [np.asarray(x0, dtype=float)]
    for _ in range(N):
        x.append(A @ x[-1])
    return np.array(x)


def quadratic_cost(x: np.ndarray, u: np.ndarray, Q: Weight = 1.0, S: Weight = 1.0,
                   R: Weight = 1.0) -> float:
    """Cost of Eq. (1) along any trajectory x (N+1, n), u (N, m)."""
    n, m = x.shape[1], u.shape[1]
    Q, S, R = as_matrix(Q, n), as_matrix(S, n), as_matrix(R, m)
    return float(sum(xt @ Q @ xt for xt in x[:-1]) + x[-1] @ S @ x[-1] + sum(ut @ R @ ut for ut in u))


def best_scalar_plant(value: Callable[[float, float], float], L_A: float, L_B: float,
                      grid: int = 81) -> tuple[float, float, float]:
    """Largest value(a, b) over scalar plants |a| <= L_A, 0 <= b <= L_B (n = m = 1).

    A grid search followed by a local refinement (bounded L-BFGS-B) of the
    five best grid points. Returns (best value, a, b).
    """
    pts = [(value(a, b), a, b) for a in np.linspace(-L_A, L_A, grid) for b in np.linspace(0.0, L_B, grid)]
    best = max(pts)
    for _, a0, b0 in sorted(pts, reverse=True)[:5]:
        res = minimize(lambda z: -value(z[0], z[1]), x0=[a0, b0], method="L-BFGS-B",
                       bounds=[(-L_A, L_A), (0.0, L_B)])
        if -res.fun > best[0]:
            best = (float(-res.fun), float(res.x[0]), float(res.x[1]))
    return best
