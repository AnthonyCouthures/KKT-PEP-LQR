"""Choice of the SDP solver.

Default: MOSEK when it is installed and licensed (fast and accurate, free for
academics), otherwise the open-source solver Clarabel that ships with cvxpy.
Set the environment variable KKT_PEP_SOLVER (e.g. to CLARABEL) to force one.

Each solver is tried with a short ladder of settings, most accurate first. The
returned label says which rung succeeded (e.g. "MOSEK", "MOSEK tol=1e-10"), so a
saved result always tells how accurately it was solved.
"""
from __future__ import annotations

import os

import cvxpy as cp

OPEN_SOLVER = "CLARABEL"


def _mosek_tol(tol: float) -> dict:
    keys = ("MSK_DPAR_INTPNT_CO_TOL_REL_GAP", "MSK_DPAR_INTPNT_CO_TOL_PFEAS", "MSK_DPAR_INTPNT_CO_TOL_DFEAS")
    return {"mosek_params": dict.fromkeys(keys, tol)}


# (label suffix, cvxpy options), most accurate first.
LADDERS = {
    # Clarabel needs a slightly larger static regularization than its default on these
    # SDPs (otherwise it can stop early on the coupled problems). Tolerances tighter than
    # its defaults (1e-8) keep the fitted plant on the boundary of its class: the Riccati
    # check then agrees to ~5e-6 instead of ~1e-4.
    "CLARABEL": [("", dict(max_iter=500, static_regularization_constant=1e-7, tol_gap_abs=1e-10,
                           tol_gap_rel=1e-10, tol_feas=1e-10, tol_ktratio=1e-8)),
                 ("default tol", dict(max_iter=500, static_regularization_constant=1e-7)),
                 ("reg=1e-6", dict(max_iter=500, static_regularization_constant=1e-6))],
    # Tight tolerances: the plant is recovered from square roots of Gram entries and fitted
    # by a second small SDP (reconstruct.py), and a looser solve leaves the fitted matrices
    # strictly inside their ball: at 1e-12 the Riccati check agrees to ~1e-6, at 1e-10 only
    # to ~1e-5. On long horizons MOSEK cannot always reach 1e-12; the next rungs are still
    # far more accurate than its defaults (~1e-8), which left a 1e-4 relative error on the
    # horizon example at N = 8, M = 32 (2e-8 at 1e-10).
    "MOSEK": [("", _mosek_tol(1e-12)), ("tol=1e-10", _mosek_tol(1e-10)), ("tol=1e-9", _mosek_tol(1e-9)),
              ("default tol", dict())],
}


def preferred_solver() -> str:
    """Solver to try first: $KKT_PEP_SOLVER, else MOSEK if installed, else Clarabel."""
    forced = os.environ.get("KKT_PEP_SOLVER")
    if forced:
        return forced.upper()
    return "MOSEK" if "MOSEK" in cp.installed_solvers() else OPEN_SOLVER


def _try(problem: cp.Problem, name: str, verbose: bool) -> str | None:
    """Label of the first rung of `name`'s ladder that solves `problem`, else None."""
    for suffix, options in LADDERS.get(name, [("", dict())]):
        try:
            problem.solve(solver=name, verbose=verbose, **options)
        except cp.error.SolverError:
            continue
        if problem.status in ("optimal", "optimal_inaccurate"):
            return f"{name} {suffix}".strip()
    return None


def solve(problem: cp.Problem, solver: str | None = None, verbose: bool = False) -> str:
    """Solve `problem` in place and return a label: the solver that succeeded and,
    if it was not its most accurate setting, which one (e.g. "MOSEK tol=1e-10").

    `solver` may be a cvxpy name or such a label (only its first word is used).
    If the preferred solver fails (e.g. MOSEK installed without a license),
    Clarabel is tried next.
    """
    name = (solver or preferred_solver()).split()[0].upper()
    for candidate in dict.fromkeys([name, OPEN_SOLVER]):
        label = _try(problem, candidate, verbose)
        if label:
            return label
    raise RuntimeError(f"no solver succeeded (last status: {problem.status!r})")
