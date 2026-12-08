"""Parameter sweeps behind the paper figures. Run from the repository root:

    python -m kkt_pep.sweeps                 # every sweep (about an hour with MOSEK)
    python -m kkt_pep.sweeps ringing         # one sweep
    python -m kkt_pep.sweeps --quick         # small horizons only (minutes, fine with Clarabel)

Each SDP is appended to data/<sweep>/worst_cases.jsonl as soon as it is solved,
so an interrupted run resumes where it stopped (use --force to recompute).
summary.csv is rewritten from the JSON lines at the end.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass

import numpy as np

from . import __version__
from .data import load_records, sweep_dir
from .problems import make_problem

LB_GRID = [float(v) for v in np.round(np.linspace(0.025, 0.6, 24), 4)] + [0.7, 0.8, 0.9, 1.0]


@dataclass
class Sweep:
    """A list of SDPs of one problem.

    Attributes:
        name: folder name in data/.
        problem: problem name (see kkt_pep.problems.PROBLEMS).
        grid: parameters of each SDP.
        used_for: where the results appear in the paper.
        scalar: also compute the best scalar plant (n = m = 1).
        low_rank: apply the trace heuristic before reconstructing the plant.
    """

    name: str
    problem: str
    grid: list[dict]
    used_for: str
    scalar: bool = False
    low_rank: bool = False

    def quick_grid(self) -> list[dict]:
        """Small horizons only (N <= 6, M <= 12)."""
        return [p for p in self.grid if p["N"] <= 6 and p.get("M", 0) <= 12]


SWEEPS = {s.name: s for s in [
    Sweep("first_step", "first_step",
          [dict(N=N, L_A=LA) for LA in (0.9, 0.95, 1.0) for N in range(1, 17)],
          used_for="Fig. 2, Fig. 3 (N=8, L_A=0.95), Sec. IV-A"),
    Sweep("ringing", "ringing",
          [dict(N=N, L_A=1.0, L_B=LB) for N in (2, 4, 6, 8, 16) for LB in LB_GRID],
          used_for="Fig. 4 (N <= 8), Sec. IV-B text (N = 16)", scalar=True),
    Sweep("ringing_vs_N", "ringing",
          [dict(N=N, L_A=LA, L_B=1.0) for LA in (1.0, 0.9) for N in range(2, 17)],
          used_for="Sec. IV-B text (plateau value per step)", scalar=True),
    Sweep("anisotropic", "anisotropic",
          [dict(N=N, L_Q=k) for k in (2.0, 5.0, 10.0) for N in (1, 2, 4, 6, 8, 10, 12, 16, 20)],
          used_for="Fig. 5, Fig. 6 (N=8, L_Q=10), Sec. V-A"),
    Sweep("horizon", "horizon",
          [dict(N=N, M=M, L_A=LA) for LA in (1.0, 0.9) for N in (1, 2, 4, 8)
           for M in sorted({N + 1, 2 * N, 4 * N, 16, 24, 32}) if M > N],
          used_for="Fig. 7, Sec. V-B", scalar=True),
]}


def run_sweep(sweep: Sweep, quick: bool = False, force: bool = False, solver: str | None = None) -> None:
    """Solve every missing point of `sweep`, then rewrite its summary.csv."""
    folder = sweep_dir(sweep.name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "worst_cases.jsonl"
    if force and path.exists():
        path.unlink()
    done = [rec["params"] for rec in load_records(sweep.name)]
    grid = sweep.quick_grid() if quick else sweep.grid
    for params in grid:
        if any(all(d.get(k) == v for k, v in params.items()) for d in done):
            continue
        problem = make_problem(sweep.problem, **params)
        wc = problem.solve(solver=solver, low_rank=sweep.low_rank)
        rec = wc.to_record()
        rec["scalar"] = problem.scalar_baseline() if sweep.scalar else None
        rec["version"] = __version__
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{sweep.name:22s} {params}  rho*={wc.value:.6f}  check={wc.verified:.6f}  "
              f"n={wc.plant.n} m={wc.plant.m}  {wc.solver} {wc.seconds:.1f}s", flush=True)
    write_summary(sweep)


def write_summary(sweep: Sweep) -> None:
    """summary.csv: every scalar field of the JSON records (no arrays)."""
    recs = load_records(sweep.name)
    if not recs:
        return
    rows = []
    for rec in recs:
        row = dict(rec["params"])
        row.update(value=rec["value"], verified=rec["verified"])
        row.update(rec["closed_forms"])
        row.update(scalar=rec.get("scalar"), n=rec["n"], m=rec["m"], norm_A=rec["norm_A"], norm_B=rec["norm_B"],
                   solver=rec["solver"], cutoff=rec.get("cutoff"), seconds=round(rec["seconds"], 3),
                   version=rec.get("version"))
        rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (sweep_dir(sweep.name) / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"sweeps to run, among {', '.join(SWEEPS)} (default: all)")
    parser.add_argument("--quick", action="store_true", help="small horizons only")
    parser.add_argument("--force", action="store_true", help="recompute points already saved")
    parser.add_argument("--solver", default=None, help="cvxpy solver name (default: MOSEK if licensed, else CLARABEL)")
    args = parser.parse_args()
    unknown = set(args.names) - set(SWEEPS)
    if unknown:
        parser.error(f"unknown sweep(s): {', '.join(sorted(unknown))}")
    for name in args.names or SWEEPS:
        run_sweep(SWEEPS[name], quick=args.quick, force=args.force, solver=args.solver)


if __name__ == "__main__":
    main()
