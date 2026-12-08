"""What a worst-case computation returns, and how it is saved.

A ``WorstCase`` keeps the SDP bound *and* the explicit realization behind it:
the plant (A*, B*, and Q*, S* for anisotropic tuning), the initial state x0*,
and the optimal LQR trajectories simulated on that plant. It is stored as one
JSON line, readable without Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lqr import LQRTrajectory


@dataclass
class Plant:
    """A concrete plant; Q, S are set only when the weights are part of the worst case."""

    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray | None = None
    S: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[1]


@dataclass
class WorstCase:
    """Result of one worst-case SDP.

    Attributes:
        problem: name of the example ("first_step", "ringing", "anisotropic", "horizon").
        params: parameters of the example (N, L_A, L_B, ...).
        value: optimal SDP value rho* (the exact worst case, Theorem 1).
        verified: criterion of the reconstructed plant, computed with the Riccati recursion (3).
            It matches `value` up to solver accuracy and is a certified lower bound.
        plant, x0: the reconstructed worst case (x0 scaled so that the normalization equals 1).
        trajectories: optimal LQR trajectories on the plant (one per coupled controller).
        open_loop: states A*^t x0 with no input.
        closed_forms: analytical values of the paper for these parameters, when available.
        solver, seconds: SDP solver used and solve time (reconstruction excluded).
        cutoff: relative eigenvalue cutoff used to factor the Gram matrices (see problems.CUTOFFS).
    """

    problem: str
    params: dict
    value: float
    verified: float
    plant: Plant
    x0: np.ndarray
    trajectories: dict[str, LQRTrajectory]
    open_loop: np.ndarray
    closed_forms: dict[str, float] = field(default_factory=dict)
    solver: str = ""
    seconds: float = 0.0
    cutoff: float | None = None

    @property
    def relative_gap(self) -> float:
        """|value - verified| / max(1, |value|): accuracy of the reconstruction."""
        return abs(self.value - self.verified) / max(1.0, abs(self.value))

    def to_record(self) -> dict:
        """Plain JSON-compatible dict (numbers and nested lists)."""
        plant = {k: v.tolist() for k, v in vars(self.plant).items() if v is not None}
        trajs = {k: {"x": t.x.tolist(), "u": t.u.tolist(), "p": t.p.tolist()} for k, t in self.trajectories.items()}
        return dict(problem=self.problem, params=self.params, value=self.value, verified=self.verified,
                    closed_forms=self.closed_forms, n=self.plant.n, m=self.plant.m,
                    norm_A=float(np.linalg.norm(self.plant.A, 2)), norm_B=float(np.linalg.norm(self.plant.B, 2)),
                    solver=self.solver, seconds=self.seconds, cutoff=self.cutoff, plant=plant, x0=self.x0.tolist(),
                    trajectories=trajs, open_loop=self.open_loop.tolist())

    @classmethod
    def from_record(cls, rec: dict) -> WorstCase:
        arr = lambda v: np.asarray(v, dtype=float)
        plant = Plant(**{k: arr(v) for k, v in rec["plant"].items()})
        trajs = {k: LQRTrajectory(arr(t["x"]), arr(t["u"]), arr(t["p"])) for k, t in rec["trajectories"].items()}
        return cls(problem=rec["problem"], params=rec["params"], value=rec["value"], verified=rec["verified"],
                   plant=plant, x0=arr(rec["x0"]), trajectories=trajs, open_loop=arr(rec["open_loop"]),
                   closed_forms=rec.get("closed_forms", {}), solver=rec.get("solver", ""),
                   seconds=rec.get("seconds", 0.0), cutoff=rec.get("cutoff"))
