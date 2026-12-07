"""Cached results in data/<sweep>/: a light CSV summary and the full worst cases.

    data/<sweep>/summary.csv         one row per SDP: parameters, rho*, Riccati check,
                                     closed forms, best scalar plant, n, m, solver, time
    data/<sweep>/worst_cases.jsonl   one JSON line per SDP: the same plus the worst-case
                                     plant (A*, B*, Q*, S*), x0* and all trajectories

Both are plain text and can be read without this package. The data folder can
be moved with the environment variable KKT_PEP_DATA.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from .results import WorstCase


def repo_folder(name: str) -> Path:
    """<repository>/<name> for a source checkout, else ./<name> (e.g. after a plain pip install)."""
    in_repo = Path(__file__).resolve().parents[2] / name
    return in_repo if in_repo.is_dir() else Path.cwd() / name


DATA_DIR = Path(os.environ.get("KKT_PEP_DATA", repo_folder("data")))


def sweep_dir(sweep: str) -> Path:
    return DATA_DIR / sweep


def load_records(sweep: str) -> list[dict]:
    """All JSON records of a sweep (empty list if it was never run)."""
    path = sweep_dir(sweep) / "worst_cases.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_summary(sweep: str, **filters) -> list[dict]:
    """Rows of summary.csv as dicts of floats, keeping rows that match every filter.

    Example: load_summary("first_step", L_A=0.9) -> rows sorted as in the file.
    """
    path = sweep_dir(sweep) / "summary.csv"
    with path.open(newline="") as f:
        rows = [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return [r for r in rows if all(_close(r.get(k), v) for k, v in filters.items())]


def load_worst_case(sweep: str, **params) -> WorstCase:
    """The stored worst case whose parameters match `params`, e.g.
    load_worst_case("first_step", N=8, L_A=0.9)."""
    for rec in load_records(sweep):
        if all(_close(rec["params"].get(k), v) for k, v in params.items()):
            return WorstCase.from_record(rec)
    raise KeyError(f"no worst case with {params} in {sweep_dir(sweep)}")


def column(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows]


def _number(v: str):
    try:
        return float(v)
    except ValueError:
        return v


def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return a == b
