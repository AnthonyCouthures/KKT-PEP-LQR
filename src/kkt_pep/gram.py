"""Gram-matrix lifting of the KKT sequences (Sec. III-C of the paper).

Vocabulary
----------
Two *spaces* carry vectors: the state space R^n and the input space R^m. Each
space holds a list of *columns* (the sequences x_t, p_t, A x_t, ... of Eq. (7)).

* A **free** column is a new unknown vector (for example y_{A,t} = A x_t).
* A **defined** column is fixed by one linear KKT equation (6a)-(6d) as a
  combination of earlier columns (for example x_{t+1} := y_{A,t} + y_{B,t}).

Writing all columns as combinations of the free ones means that the KKT
equalities E Psi^T = 0 of Eq. (13) hold by construction. With the free columns
first, E = [-T, I] and V = [I; T] is a basis of ker(E). The SDP variable is the
Gram matrix W of the free columns, and the full Gram matrix is G = V W V^T as
in Eq. (14). (The paper uses an orthonormal V; any basis of ker(E) gives the
same feasible set, and this sparse one keeps every Gram entry short.)

A ``Vec`` is a vector of one space written in the free coordinates, so the
inner product <a, b> is the linear function c_a^T W c_b of W.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import scipy.sparse as sp


class Vec:
    """A vector of one space, as a sparse combination {free index: coefficient}."""

    __slots__ = ("space", "coeffs")

    def __init__(self, space: Space, coeffs: dict[int, float]):
        self.space = space
        self.coeffs = {k: v for k, v in coeffs.items() if v != 0.0}

    def __add__(self, other: Vec) -> Vec:
        if isinstance(other, (int, float)) and other == 0:   # lets sum() start from 0
            return self
        if other.space is not self.space:
            raise ValueError("cannot add vectors of different spaces")
        coeffs = dict(self.coeffs)
        for k, v in other.coeffs.items():
            coeffs[k] = coeffs.get(k, 0.0) + v
        return Vec(self.space, coeffs)

    __radd__ = __add__

    def __neg__(self) -> Vec:
        return Vec(self.space, {k: -v for k, v in self.coeffs.items()})

    def __sub__(self, other: Vec) -> Vec:
        return self + (-other)

    def __mul__(self, a: float) -> Vec:
        return Vec(self.space, {k: a * v for k, v in self.coeffs.items()})

    __rmul__ = __mul__


class Space:
    """The columns of one Gram matrix (state space or input space)."""

    def __init__(self, name: str):
        self.name = name
        self.labels: list[str] = []          # every column, in creation order
        self.is_free: list[bool] = []
        self.rows: list[dict[int, float]] = []   # row of V for each column
        self.n_free = 0

    def zero(self) -> Vec:
        return Vec(self, {})

    def free(self, label: str) -> Vec:
        """New unknown column."""
        j = self.n_free
        self.n_free += 1
        self._append(label, True, {j: 1.0})
        return Vec(self, {j: 1.0})

    def define(self, label: str, combo: Vec) -> Vec:
        """New column fixed by a KKT equation: label := combo."""
        if combo.space is not self:
            raise ValueError("combo lives in another space")
        self._append(label, False, dict(combo.coeffs))
        return Vec(self, dict(combo.coeffs))

    def _append(self, label: str, free: bool, row: dict[int, float]) -> None:
        self.labels.append(label)
        self.is_free.append(free)
        self.rows.append(row)

    @property
    def free_labels(self) -> list[str]:
        return [lab for lab, f in zip(self.labels, self.is_free) if f]

    def coords(self, vecs: list[Vec]) -> sp.csc_matrix:
        """Matrix whose j-th column holds the free coordinates of vecs[j]."""
        r, c, v = [], [], []
        for j, x in enumerate(vecs):
            for i, a in x.coeffs.items():
                r.append(i)
                c.append(j)
                v.append(a)
        return sp.csc_matrix((v, (r, c)), shape=(self.n_free, len(vecs)))

    def V(self) -> np.ndarray:
        """Basis of ker(E) (Eq. 14): every column in terms of the free ones."""
        V = np.zeros((len(self.labels), self.n_free))
        for i, row in enumerate(self.rows):
            for j, a in row.items():
                V[i, j] = a
        return V


class GramProblem:
    """The SDP variables W_x, W_u of Eq. (14) and Gram-block expressions."""

    def __init__(self):
        self.state = Space("state")
        self.input = Space("input")
        self.W: dict[str, cp.Variable] = {}

    def spaces(self) -> list[Space]:
        return [self.state, self.input]

    def build_variables(self) -> None:
        """Create one PSD variable per non-empty space (call once all columns exist)."""
        for s in self.spaces():
            if s.n_free:
                self.W[s.name] = cp.Variable((s.n_free, s.n_free), PSD=True, name=f"W_{s.name}")

    def block(self, a: list[Vec], b: list[Vec]) -> cp.Expression:
        """Matrix of inner products [<a_i, b_j>], linear in W."""
        s = a[0].space
        return s.coords(a).T @ self.W[s.name] @ s.coords(b)

    def inner(self, a: Vec, b: Vec) -> cp.Expression:
        return self.block([a], [b])[0, 0]

    def sqnorm(self, a: Vec) -> cp.Expression:
        return self.inner(a, a)

    def trace(self) -> cp.Expression:
        """tr(W_x) + tr(W_u): the low-rank (trace) heuristic of Sec. III-C."""
        return sum(cp.trace(W) for W in self.W.values())
