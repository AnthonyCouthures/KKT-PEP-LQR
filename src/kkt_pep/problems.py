"""The four worst-case problems of the paper (Table I).

Each class builds the SDP of Theorem 1 (or Corollary 1 for two coupled
trajectories) over A in L_{L_A} and B in L_{L_B}, in every dimension:

    rho* = max  criterion(G_x, G_u)   s.t.  normalization(G_x, G_u) <= 1,
                Lemma 1 conditions on the stored data of A, B (and Q, S).

and knows how to evaluate the same criterion on any concrete plant with the
Riccati recursion. ``solve()`` returns a ``WorstCase``: the bound, the explicit
worst-case plant and its trajectories.

    >>> from kkt_pep.problems import FirstStepAmplification
    >>> wc = FirstStepAmplification(N=4, L_A=1.0).solve()
    >>> round(wc.value, 3)          # Sec. IV-A: ||x_1||^2 can reach 1.25 ||x_0||^2
    1.25
"""
from __future__ import annotations

import time

import cvxpy as cp
import numpy as np
from scipy.linalg import eigh

from . import closed_forms as cf
from .gram import GramProblem, Vec
from .kkt import kkt_trajectory
from .lqr import LQRTrajectory, best_scalar_plant, lqr_trajectory, open_loop
from .operators import NormBall, SymmetricSector
from .reconstruct import numeric, reconstruct
from .results import Plant, WorstCase
from .solver import solve as run_solver

Terms = list[tuple[Vec, float]]   # sum_k coef_k ||v_k||^2

# Reconstruction (see WorstCaseProblem._realize): relative eigenvalue cutoffs tried in
# turn (1e-5 is the one of Sec. IV), target relative gap between SDP and Riccati values,
# and largest plant for which the worst x0 is searched (n(n+1)/2 Riccati runs).
CUTOFFS = (1e-5, 1e-7, 1e-9)
TARGET_GAP = 1e-6
MAX_N_WORST_X0 = 60


class WorstCaseProblem:
    """Shared machinery. Subclasses set ``name``, build their trajectories in
    ``__init__`` and implement ``simulate`` and ``measure``."""

    name = ""

    def __init__(self, params: dict, L_A: float, L_B: float):
        self.params = params
        self.gp = GramProblem()
        X, U = self.gp.state, self.gp.input
        self.A = NormBall("A", L_A, X, X)
        self.B = NormBall("B", L_B, U, X)
        self.operators: list = [self.A, self.B]
        self.x0 = X.free("x0")

    def _finish(self, objective: Terms, normalization: Terms) -> None:
        """Create the Gram variables, the interpolation constraints and the criterion."""
        gp = self.gp
        gp.build_variables()
        quad = lambda terms: sum(coef * gp.sqnorm(v) for v, coef in terms)
        self.objective = quad(objective)
        self.constraints = [c for op in self.operators for c in op.constraints(gp)] + [quad(normalization) <= 1]

    # ---------------------------------------------------------------- concrete plants
    def simulate(self, plant: Plant, x0: np.ndarray) -> dict[str, LQRTrajectory]:
        """Optimal LQR trajectories of this problem on a concrete plant."""
        raise NotImplementedError

    def measure(self, trajectories: dict[str, LQRTrajectory]) -> tuple[float, float]:
        """(criterion, normalization) along concrete trajectories."""
        raise NotImplementedError

    def criterion(self, plant: Plant, x0: np.ndarray) -> float:
        """Normalized criterion Phi / normalization for this plant and initial state."""
        num, den = self.measure(self.simulate(plant, x0))
        return num / den

    def worst_initial_state(self, plant: Plant) -> tuple[float, np.ndarray]:
        """Worst x0 for a *fixed* plant: largest generalized eigenvalue of the two
        quadratic forms x0 -> (criterion, normalization), built by polarization."""
        n = plant.n
        f = lambda x0: np.array(self.measure(self.simulate(plant, x0)))
        diag = [f(e) for e in np.eye(n)]
        Num, Den = np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                v = diag[i] if i == j else (f(np.eye(n)[i] + np.eye(n)[j]) - diag[i] - diag[j]) / 2
                Num[i, j] = Num[j, i] = v[0]
                Den[i, j] = Den[j, i] = v[1]
        lam, vecs = eigh(Num, Den + 1e-12 * np.trace(Den) * np.eye(n))
        return float(lam[-1]), vecs[:, -1] / np.linalg.norm(vecs[:, -1])

    def closed_forms(self) -> dict[str, float]:
        """Analytical values of the paper for these parameters (empty if none)."""
        return {}

    def scalar_baseline(self) -> float | None:
        """Best scalar plant (n = m = 1), when the paper compares with it."""
        return None

    def _best_scalar(self) -> float:
        value = lambda a, b: self.criterion(Plant(np.array([[a]]), np.array([[b]])), np.ones(1))
        return best_scalar_plant(value, self.A.L, self.B.L)[0]

    # ---------------------------------------------------------------- the SDP
    def solve(self, solver: str | None = None, low_rank: bool = False) -> WorstCase:
        """Solve the SDP, reconstruct the worst-case plant and check it with Riccati.

        Args:
            solver: cvxpy solver name; default MOSEK if licensed, else Clarabel.
            low_rank: also run the trace heuristic of Sec. III-C (among the optimal
                Gram matrices, minimize tr(W_x) + tr(W_u)) to get a low-dimensional plant.
        """
        t0 = time.perf_counter()
        prob = cp.Problem(cp.Maximize(self.objective), self.constraints)
        used = run_solver(prob, solver)
        value = float(prob.value)
        if low_rank:
            self._minimize_trace(value, used)
        seconds = time.perf_counter() - t0

        verified, plant, x0, cutoff = self._realize(value)
        trajectories = self.simulate(plant, x0)
        return WorstCase(problem=self.name, params=self.params, value=value, verified=verified,
                         plant=plant, x0=x0, trajectories=trajectories,
                         open_loop=open_loop(plant.A, x0, max(len(t.u) for t in trajectories.values())),
                         closed_forms=self.closed_forms(), solver=used, seconds=seconds, cutoff=cutoff)

    def _realize(self, value: float) -> tuple[float, Plant, np.ndarray, float]:
        """Explicit worst-case plant from the solved Gram matrices, checked with Riccati.

        The Gram spectrum often decays smoothly, without a clear rank gap, so a
        fixed eigenvalue cutoff can drop directions that still matter. We try the
        cutoffs of CUTOFFS in turn (each keeps more directions, so the plant grows)
        and stop at the first whose Riccati value is within TARGET_GAP of the SDP
        value; otherwise we keep the best one. Every candidate is a plant of the
        class, so its value is a valid lower bound whichever is kept. For each
        plant, x0 is the worst initial state of that plant (sign aligned with x0*).

        Returns (verified value, plant, x0 with normalization 1, cutoff used).
        """
        best = None
        for cutoff in CUTOFFS:
            F, mats = reconstruct(self.gp, self.operators, rel_tol=cutoff)
            plant = Plant(A=mats["A"], B=mats["B"], Q=mats.get("Q"), S=mats.get("S"))
            x0_gram = numeric(F["state"], self.gp.state, [self.x0]).ravel()
            candidates = [x0_gram]
            if plant.n <= MAX_N_WORST_X0:
                x0_best = self.worst_initial_state(plant)[1]
                candidates.append(x0_best if x0_best @ x0_gram >= 0 else -x0_best)
            for x0 in candidates:
                num, den = self.measure(self.simulate(plant, x0))
                if den > 0 and (best is None or num / den > best[0]):
                    best = (num / den, plant, x0 / np.sqrt(den), cutoff)      # normalization = 1
            if value - best[0] <= TARGET_GAP * abs(value):
                break
        return best

    def _minimize_trace(self, value: float, solver: str) -> None:
        for rel in (1e-6, 1e-4):          # the second tolerance is for less accurate solvers
            prob = cp.Problem(cp.Minimize(self.gp.trace()),
                              self.constraints + [self.objective >= value - rel * max(1.0, abs(value))])
            try:
                run_solver(prob, solver)
                return
            except (RuntimeError, cp.error.SolverError):
                continue
        raise RuntimeError("trace heuristic failed")


def _sqsum(v: np.ndarray) -> float:
    return float(np.sum(np.asarray(v) ** 2))


# ===================================================================== Sec. IV-A
class FirstStepAmplification(WorstCaseProblem):
    """Phi = ||x_step||^2 / ||x_0||^2, one trajectory, Q = qI, R = rI, S = sI (default step 1).

    Theorem 2 gives the exact value for step = 1.
    """

    name = "first_step"

    def __init__(self, N: int, L_A: float, L_B: float = 1.0, q: float = 1.0, r: float = 1.0, s: float = 1.0,
                 step: int = 1):
        super().__init__(dict(N=N, L_A=L_A, L_B=L_B, q=q, r=r, s=s, step=step), L_A, L_B)
        self.N, self.q, self.r, self.s, self.step = N, q, r, s, step
        self.traj = kkt_trajectory(self.gp, self.A, self.B, self.x0, N, Q=q, S=s, r=r)
        self._finish(objective=[(self.traj.x[step], 1.0)], normalization=[(self.x0, 1.0)])

    def simulate(self, plant, x0):
        return {"lqr": lqr_trajectory(plant.A, plant.B, x0, self.N, self.q, self.s, self.r)}

    def measure(self, trajectories):
        x = trajectories["lqr"].x
        return _sqsum(x[self.step]), _sqsum(x[0])

    def closed_forms(self):
        if self.step != 1:
            return {}
        p = self.params
        return {"theorem_2": cf.first_step_amplification(self.N, p["L_A"], p["L_B"], self.q, self.r, self.s)}

    def scalar_baseline(self):
        return self._best_scalar()


# ===================================================================== Sec. IV-B
class ActuatorRinging(WorstCaseProblem):
    """Phi_ring = sum_{t=0}^{N-2} ||u_{t+1} - u_t||^2 / ||x_0||^2, Eq. (17)."""

    name = "ringing"

    def __init__(self, N: int, L_A: float, L_B: float, q: float = 1.0, r: float = 1.0, s: float = 1.0):
        if N < 2:
            raise ValueError("ringing needs N >= 2")
        super().__init__(dict(N=N, L_A=L_A, L_B=L_B, q=q, r=r, s=s), L_A, L_B)
        self.N, self.q, self.r, self.s = N, q, r, s
        self.traj = kkt_trajectory(self.gp, self.A, self.B, self.x0, N, Q=q, S=s, r=r)
        u = self.traj.u
        self._finish(objective=[(u[t + 1] - u[t], 1.0) for t in range(N - 1)], normalization=[(self.x0, 1.0)])

    def simulate(self, plant, x0):
        return {"lqr": lqr_trajectory(plant.A, plant.B, x0, self.N, self.q, self.s, self.r)}

    def measure(self, trajectories):
        t = trajectories["lqr"]
        return _sqsum(np.diff(t.u, axis=0)), _sqsum(t.x[0])

    def scalar_baseline(self):
        return self._best_scalar()


# ===================================================================== Sec. V-A
class AnisotropicTuning(WorstCaseProblem):
    """Phi_aniso of Eq. (18): extra cumulative state energy of the tuned controller
    (Q, rI, S) with Q, S in S_{mu_Q, L_Q} over the baseline (I, rI, I), same plant
    and same x0, normalized by the baseline energy sum_{t=1}^N ||x_t^(I)||^2 <= 1.

    mu_Q = L_Q is isotropic tuning Q = S = L_Q I (never increases the energy).
    """

    name = "anisotropic"

    def __init__(self, N: int, L_Q: float, mu_Q: float = 1.0, L_A: float = 1.0, L_B: float = 1.0,
                 r: float = 1.0):
        super().__init__(dict(N=N, L_Q=L_Q, mu_Q=mu_Q, L_A=L_A, L_B=L_B, r=r), L_A, L_B)
        self.N, self.r = N, r
        if mu_Q == L_Q:
            Q = S = L_Q
        else:
            Q = SymmetricSector("Q", mu_Q, L_Q, self.gp.state)
            S = SymmetricSector("S", mu_Q, L_Q, self.gp.state)
            self.operators += [Q, S]
        self.tuned = kkt_trajectory(self.gp, self.A, self.B, self.x0, N, Q=Q, S=S, r=r, tag="Q_")
        self.baseline = kkt_trajectory(self.gp, self.A, self.B, self.x0, N, Q=1.0, S=1.0, r=r, tag="I_")
        energy = lambda tr, sign: [(x, sign) for x in tr.x[1:]]
        self._finish(objective=energy(self.tuned, 1.0) + energy(self.baseline, -1.0),
                     normalization=energy(self.baseline, 1.0))

    def simulate(self, plant, x0):
        p = self.params
        Q = plant.Q if plant.Q is not None else p["L_Q"]
        S = plant.S if plant.S is not None else Q
        return {"tuned": lqr_trajectory(plant.A, plant.B, x0, self.N, Q, S, self.r),
                "baseline": lqr_trajectory(plant.A, plant.B, x0, self.N, 1.0, 1.0, self.r)}

    def measure(self, trajectories):
        EQ, EI = _sqsum(trajectories["tuned"].x[1:]), _sqsum(trajectories["baseline"].x[1:])
        return EQ - EI, EI

    def closed_forms(self):
        p = self.params
        return {"delay_line_lower": cf.anisotropic_delay_line(self.N, p["mu_Q"], p["L_Q"], p["L_B"], self.r),
                "upper_bound": cf.anisotropic_upper_bound(p["mu_Q"], p["L_Q"])}


# ===================================================================== Sec. V-B
class HorizonSensitivity(WorstCaseProblem):
    """Phi_horizon = ||u_0^(N) - u_0^(M)||^2 / ||x_0||^2, Eq. (21): two LQR controllers
    with horizons N < M on the same plant and initial state (Corollary 1)."""

    name = "horizon"

    def __init__(self, N: int, M: int, L_A: float, L_B: float = 1.0, q: float = 1.0, r: float = 1.0,
                 s: float = 1.0):
        if not N < M:
            raise ValueError("N < M")
        super().__init__(dict(N=N, M=M, L_A=L_A, L_B=L_B, q=q, r=r, s=s), L_A, L_B)
        self.N, self.M, self.q, self.r, self.s = N, M, q, r, s
        self.short = kkt_trajectory(self.gp, self.A, self.B, self.x0, N, Q=q, S=s, r=r, tag="N_")
        self.long = kkt_trajectory(self.gp, self.A, self.B, self.x0, M, Q=q, S=s, r=r, tag="M_")
        self._finish(objective=[(self.short.u[0] - self.long.u[0], 1.0)], normalization=[(self.x0, 1.0)])

    def simulate(self, plant, x0):
        traj = lambda H: lqr_trajectory(plant.A, plant.B, x0, H, self.q, self.s, self.r)
        return {"horizon_N": traj(self.N), "horizon_M": traj(self.M)}

    def measure(self, trajectories):
        du = trajectories["horizon_N"].u[0] - trajectories["horizon_M"].u[0]
        return _sqsum(du), _sqsum(trajectories["horizon_N"].x[0])

    def closed_forms(self):
        p = self.params
        args = (self.N, self.M, p["L_A"], self.q, self.r, self.s)
        return {"theorem_3": cf.horizon_sensitivity(*args), "actuator_norm_b": cf.horizon_actuator_norm(*args)}

    def scalar_baseline(self):
        return self._best_scalar()


PROBLEMS = {cls.name: cls for cls in (FirstStepAmplification, ActuatorRinging, AnisotropicTuning, HorizonSensitivity)}


def make_problem(name: str, **params) -> WorstCaseProblem:
    """Build a problem from its name and parameters, e.g. make_problem("ringing", N=4, L_A=1, L_B=0.4)."""
    return PROBLEMS[name](**params)
