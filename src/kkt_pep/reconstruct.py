"""From optimal Gram matrices back to an explicit worst-case plant (Sec. III-C).

1. Sequence factorization: W = F^T F, so the free columns become vectors F[:, j]
   in R^n (state) and R^m (input), with n = rank(W_x) and m = rank(W_u).
2. Matrix recovery: for each operator, find a matrix of its class that maps the
   recorded data (y = M x, q = M^T p). Lemma 1 guarantees one exists; we solve a
   small least-squares problem over the class and then remove solver slack.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from .gram import GramProblem, Space, Vec
from .operators import NormBall, Operator, SymmetricSector
from .solver import solve

EIG_TOL = 1e-5   # default relative cutoff on the eigenvalues of W, as in Sec. IV (problems.py tries smaller ones too)


def factor(W: np.ndarray, rel_tol: float = EIG_TOL) -> np.ndarray:
    """F with F^T F ~= W; one row per significant eigen-direction (so n = rank W)."""
    W = (W + W.T) / 2
    lam, U = np.linalg.eigh(W)
    keep = lam > rel_tol * max(lam.max(), 1e-14)
    if not keep.any():                  # all vectors are zero (e.g. B* = 0): dimension 1
        return np.zeros((1, W.shape[0]))
    return (U[:, keep] * np.sqrt(lam[keep])).T


def numeric(F: np.ndarray, space: Space, vecs: list[Vec]) -> np.ndarray:
    """Vectors of `vecs` as columns of a (dim x len(vecs)) array."""
    if not vecs:
        return np.zeros((F.shape[0], 0))
    return F @ space.coords(vecs).toarray()


def fit_norm_ball(X, Y, P, Qa, L: float) -> np.ndarray:
    """M with ||M||_2 <= L closest (least squares) to M X = Y and M^T P = Qa."""
    M = cp.Variable((Y.shape[0], X.shape[0]))
    residual = cp.sum_squares(M @ X - Y)
    if P.shape[1]:
        residual = residual + cp.sum_squares(M.T @ P - Qa)
    solve(cp.Problem(cp.Minimize(residual), [cp.sigma_max(M) <= L]))
    Mv = M.value
    norm = np.linalg.norm(Mv, 2)
    return Mv * (L / norm) if norm > L else Mv        # remove solver slack: stay in the class


def fit_symmetric_sector(X, Y, mu: float, L: float) -> np.ndarray:
    """Symmetric M with mu I <= M <= L I closest (least squares) to M X = Y."""
    n = X.shape[0]
    M = cp.Variable((n, n), symmetric=True)
    solve(cp.Problem(cp.Minimize(cp.sum_squares(M @ X - Y)), [M >> mu * np.eye(n), M << L * np.eye(n)]))
    lam, U = np.linalg.eigh((M.value + M.value.T) / 2)
    return (U * np.clip(lam, mu, L)) @ U.T             # remove solver slack: stay in the class


def reconstruct(gp: GramProblem, operators: list[Operator], rel_tol: float = EIG_TOL
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Factor the solved Gram matrices and fit every operator.

    Returns (F, matrices): F["state"], F["input"] are the factors, and
    matrices maps operator names ("A", "B", "Q", "S") to explicit matrices.
    """
    F = {name: factor(W.value, rel_tol) for name, W in gp.W.items()}
    mats = {}
    for op in operators:
        if isinstance(op, NormBall):
            Fd, Fc = F[op.domain.name], F[op.codomain.name]
            mats[op.name] = fit_norm_ball(numeric(Fd, op.domain, op.X), numeric(Fc, op.codomain, op.Y),
                                          numeric(Fc, op.codomain, op.P), numeric(Fd, op.domain, op.Q), op.L)
        elif isinstance(op, SymmetricSector):
            Fs = F[op.space.name]
            mats[op.name] = fit_symmetric_sector(numeric(Fs, op.space, op.X), numeric(Fs, op.space, op.Y),
                                                 op.mu, op.L)
    return F, mats
