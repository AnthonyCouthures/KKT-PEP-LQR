"""Choice of the SDP solver.

Default: MOSEK when it is installed and licensed (fast and accurate, free for
academics), otherwise the open-source solver Clarabel that ships with cvxpy.
Set the environment variable KKT_PEP_SOLVER (e.g. to CLARABEL) to force one.

Clarabel needs a slightly larger static regularization than its default on
these SDPs (otherwise it can stop early on the coupled problems); with the
settings below it agrees with MOSEK to about 1e-6 on every example tested.
"""
from __future__ import annotations

import os

import cvxpy as cp

OPEN_SOLVER = "CLARABEL"
OPTIONS = {
    "CLARABEL": [dict(max_iter=500, static_regularization_constant=1e-7),
                 dict(max_iter=500, static_regularization_constant=1e-6)],   # retry if the first fails
    # Tight tolerances: the plant is recovered from square roots of Gram entries, so a
    # 1e-8 error in G becomes ~1e-4 in the plant; at 1e-12 the Riccati check agrees to ~1e-6.
    "MOSEK": [dict(mosek_params={"MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-12, "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-12,
                                 "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-12}),
              dict()],
}


def preferred_solver() -> str:
    """Solver to try first: $KKT_PEP_SOLVER, else MOSEK if installed, else Clarabel."""
    forced = os.environ.get("KKT_PEP_SOLVER")
    if forced:
        return forced.upper()
    return "MOSEK" if "MOSEK" in cp.installed_solvers() else OPEN_SOLVER


def _try(problem: cp.Problem, name: str, verbose: bool) -> bool:
    for options in OPTIONS.get(name, [dict()]):
        try:
            problem.solve(solver=name, verbose=verbose, **options)
        except cp.error.SolverError:
            continue
        if problem.status in ("optimal", "optimal_inaccurate"):
            return True
    return False


def solve(problem: cp.Problem, solver: str | None = None, verbose: bool = False) -> str:
    """Solve `problem` in place and return the name of the solver that succeeded.

    If the preferred solver fails (e.g. MOSEK installed without a license),
    Clarabel is tried next.
    """
    name = (solver or preferred_solver()).upper()
    for candidate in dict.fromkeys([name, OPEN_SOLVER]):
        if _try(problem, candidate, verbose):
            return candidate
    raise RuntimeError(f"no solver succeeded (last status: {problem.status!r})")
