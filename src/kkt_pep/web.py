"""Export the stored worst cases for the static web page (docs/index.html).

    python -m kkt_pep.web            # writes docs/data/<sweep>.js

The page cannot solve SDPs: it shows the stored ones (data/<sweep>/worst_cases.jsonl)
and computes the closed forms and the Riccati recursion itself. Each file keeps,
per SDP, what the page draws: parameters, bound, Riccati check, closed forms, the
worst-case plant [A* | B*] and the trajectories, rounded to keep the files small.

The files are JavaScript (one assignment each), not JSON, so that the page also works
when opened directly from the disk (browsers refuse to fetch JSON from file://).
"""
from __future__ import annotations

import json

import numpy as np

from .data import load_records, repo_folder
from .lqr import quadratic_cost
from .results import WorstCase

WEB_DATA = repo_folder("docs") / "data"
SWEEPS = ("first_step", "ringing", "anisotropic", "horizon")


def _r(values, digits: int = 4):
    """Round numbers (or nested lists of numbers) for a compact JSON file."""
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def _along(u: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Signed components of the inputs u_t along one direction (shows sign alternation)."""
    return u @ (direction / max(np.linalg.norm(direction), 1e-300))


def _series(wc: WorstCase) -> dict:
    """Time series drawn by the page, per example."""
    t = wc.trajectories
    if wc.problem == "first_step":
        lqr = t["lqr"]
        return dict(x=_r(np.linalg.norm(lqr.x, axis=1)), x_open=_r(np.linalg.norm(wc.open_loop, axis=1)),
                    J=round(lqr.cost, 4), J_open=round(quadratic_cost(wc.open_loop, np.zeros_like(lqr.u)), 4))
    if wc.problem == "ringing":
        u = t["lqr"].u
        return dict(u=_r(_along(u, u[0])), x=_r(np.linalg.norm(t["lqr"].x, axis=1)))
    if wc.problem == "anisotropic":
        return dict(e_tuned=_r(np.sum(t["tuned"].x ** 2, axis=1)), e_base=_r(np.sum(t["baseline"].x ** 2, axis=1)))
    if wc.problem == "horizon":
        uN, uM = t["horizon_N"].u, t["horizon_M"].u
        return dict(uN=_r(_along(uN, uM[0])), uM=_r(_along(uM, uM[0])))
    raise ValueError(wc.problem)


def export_record(rec: dict) -> dict:
    wc = WorstCase.from_record(rec)
    AB = np.hstack([wc.plant.A, wc.plant.B])
    return dict(params=rec["params"], value=round(wc.value, 8), verified=round(wc.verified, 8),
                closed_forms={k: round(v, 8) for k, v in wc.closed_forms.items()},
                scalar=None if rec.get("scalar") is None else round(rec["scalar"], 8),
                n=wc.plant.n, m=wc.plant.m, norm_A=round(rec["norm_A"], 4), norm_B=round(rec["norm_B"], 4),
                plant=_r(AB, 3), **_series(wc))


def main() -> None:
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    for sweep in SWEEPS:
        records = [export_record(rec) for rec in load_records(sweep)]
        path = WEB_DATA / f"{sweep}.js"
        path.write_text(f"(window.KKT_PEP_DATA ||= {{}})[{json.dumps(sweep)}] = "
                        + json.dumps(records, separators=(",", ":")) + ";\n")
        print(f"{sweep:14s} {len(records):4d} worst cases -> {path} ({path.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
