"""Operator classes and their interpolation conditions (Lemma 1, from [22]).

An unknown matrix M is only seen through data pairs:

* forward pairs  y = M x   (columns X -> Y),
* adjoint pairs  q = M^T p (columns P -> Q).

Lemma 1 says that such data come from *some* matrix of the class if and only if
a few quadratic conditions hold. In Gram form they are linear equalities and
LMIs in W, which is what makes the worst-case problem a convex SDP (Thm. 1).
"""
from __future__ import annotations

import cvxpy as cp

from .gram import GramProblem, Space, Vec


def _psd(M: cp.Expression) -> cp.Constraint:
    """M >= 0 in the Loewner order (a 1x1 block is a plain inequality)."""
    if M.shape == (1, 1):
        return M >= 0
    return (M + M.T) / 2 >> 0


class NormBall:
    """Class L_L = {M : ||M||_2 <= L}, any shape (Lemma 1, part 1).

    Args:
        name: "A" or "B" (used to name the reconstructed matrix).
        L: spectral-norm bound.
        domain, codomain: spaces of x and of y = M x.
    """

    def __init__(self, name: str, L: float, domain: Space, codomain: Space):
        self.name, self.L = name, L
        self.domain, self.codomain = domain, codomain
        self.X: list[Vec] = []   # inputs of forward evaluations
        self.Y: list[Vec] = []   # y = M x
        self.P: list[Vec] = []   # inputs of adjoint evaluations
        self.Q: list[Vec] = []   # q = M^T p

    def forward(self, x: Vec, y: Vec) -> None:
        """Record the pair y = M x."""
        self.X.append(x)
        self.Y.append(y)

    def adjoint(self, p: Vec, q: Vec) -> None:
        """Record the pair q = M^T p."""
        self.P.append(p)
        self.Q.append(q)

    def constraints(self, gp: GramProblem) -> list[cp.Constraint]:
        """Eq. (9): X^T Q - Y^T P = 0,  L^2 X^T X - Y^T Y >= 0,  L^2 P^T P - Q^T Q >= 0."""
        L2, out = self.L ** 2, []
        if self.X and self.P:
            out.append(gp.block(self.X, self.Q) - gp.block(self.Y, self.P) == 0)      # (9a)
        if self.X:
            out.append(_psd(L2 * gp.block(self.X, self.X) - gp.block(self.Y, self.Y)))  # (9b)
        if self.P:
            out.append(_psd(L2 * gp.block(self.P, self.P) - gp.block(self.Q, self.Q)))  # (9c)
        return out


class SymmetricSector:
    """Class S_{mu,L} = {M = M^T : mu I <= M <= L I} (Lemma 1, part 2).

    Used for anisotropic penalties Q and S. Since M = M^T, only forward pairs
    are needed.
    """

    def __init__(self, name: str, mu: float, L: float, space: Space):
        if not mu < L:
            raise ValueError("use a plain number for an isotropic weight mu = L (Remark 1)")
        self.name, self.mu, self.L, self.space = name, mu, L, space
        self.X: list[Vec] = []
        self.Y: list[Vec] = []

    def forward(self, x: Vec, y: Vec) -> None:
        """Record the pair y = M x."""
        self.X.append(x)
        self.Y.append(y)

    def constraints(self, gp: GramProblem) -> list[cp.Constraint]:
        """Eq. (10): X^T Y = Y^T X  and  (Y - mu X)^T (L X - Y) >= 0."""
        XY = gp.block(self.X, self.Y)
        out = []
        if len(self.X) > 1:
            out.append(XY - XY.T == 0)                                               # (10a)
        sym = (XY + XY.T) / 2
        out.append(_psd((self.L + self.mu) * sym - gp.block(self.Y, self.Y)
                        - self.mu * self.L * gp.block(self.X, self.X)))              # (10b)
        return out


Operator = NormBall | SymmetricSector
