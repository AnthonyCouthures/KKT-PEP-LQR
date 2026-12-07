"""One optimal finite-horizon LQR trajectory, written as KKT equalities (Sec. II-B).

The trajectory solves problem (1) if and only if there are co-states p_t with

    x_{t+1} = A x_t + B u_t                  (4a)
    0       = R u_t + B^T p_{t+1}            (4b)
    p_t     = Q x_t + A^T p_{t+1}            (4c)
    p_N     = S x_N                          (4d)

Every matrix-vector product becomes its own free column (Eq. 5): y_{A,t} = A x_t,
y_{B,t} = B u_t, q_{A,t} = A^T p_{t+1}, q_{B,t} = B^T p_{t+1} (and y_{Q,t} = Q x_t,
y_S = S x_N for anisotropic weights). Equations (4) are then linear (Eq. 6) and
the products are tied to the unknown matrices by the operator objects.
"""
from __future__ import annotations

from dataclasses import dataclass

from .gram import GramProblem, Vec
from .operators import NormBall, SymmetricSector

Weight = float | SymmetricSector   # a number q means Q = q I (Remark 1)


@dataclass
class KKTTrajectory:
    """The sequences of one trajectory, as vectors of the Gram problem."""

    x: list[Vec]   # x_0 .. x_N        (state space)
    u: list[Vec]   # u_0 .. u_{N-1}    (input space)
    p: list[Vec]   # p_0 .. p_N        (state space)


def kkt_trajectory(gp: GramProblem, A: NormBall, B: NormBall, x0: Vec, N: int,
                   Q: Weight = 1.0, S: Weight = 1.0, r: float = 1.0, tag: str = "") -> KKTTrajectory:
    """Add the optimal LQR trajectory of horizon N from x0 on the plant (A, B).

    Args:
        gp: the Gram problem that receives the new columns.
        A, B: operators of the plant; their data pairs are recorded here.
        x0: initial state (a column already in gp.state).
        N: horizon.
        Q, S: state and terminal weights, a number q (Q = q I) or a SymmetricSector.
        r: input weight, R = r I.
        tag: prefix of the column labels, to tell coupled trajectories apart.
    """
    X, U = gp.state, gp.input
    x, u, p_rhs = [x0], [], []
    for t in range(N):
        yA = X.free(f"{tag}yA{t}")                      # A x_t
        yB = X.free(f"{tag}yB{t}")                      # B u_t
        qA = X.free(f"{tag}qA{t}")                      # A^T p_{t+1}
        qB = U.free(f"{tag}qB{t}")                      # B^T p_{t+1}
        if isinstance(Q, SymmetricSector):
            yQ = X.free(f"{tag}yQ{t}")                  # Q x_t
            Q.forward(x[t], yQ)
        else:
            yQ = Q * x[t]
        u.append(U.define(f"{tag}u{t}", (-1.0 / r) * qB))          # (6c): R u_t = -B^T p_{t+1}
        x.append(X.define(f"{tag}x{t + 1}", yA + yB))              # (6a)
        p_rhs.append((yQ, qA, yA, yB, qB))
    if isinstance(S, SymmetricSector):
        yS = X.free(f"{tag}yS")                         # S x_N
        S.forward(x[N], yS)
    else:
        yS = S * x[N]
    p = [X.define(f"{tag}p{t}", yQ + qA) for t, (yQ, qA, *_) in enumerate(p_rhs)]   # (6b)
    p.append(X.define(f"{tag}p{N}", yS))                                           # (6d)
    for t, (_, qA, yA, yB, qB) in enumerate(p_rhs):
        A.forward(x[t], yA)
        A.adjoint(p[t + 1], qA)
        B.forward(u[t], yB)
        B.adjoint(p[t + 1], qB)
    return KKTTrajectory(x=x, u=u, p=p)
