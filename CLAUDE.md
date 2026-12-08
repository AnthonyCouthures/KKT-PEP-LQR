# KKT-PEP-LQR

Companion code of the journal paper "Exact Worst-Case Analysis of Finite-Horizon LQR via Performance Estimation".
The paper source lives outside this repo (`Journal/PEP/PEP_Anthony.tex`), so keep figure names in sync with it.

## Commands
- Tests: `pytest` (the encoding test needs no solver; the rest solve small SDPs)
- Figures from stored data: `python -m kkt_pep.figures [fig2 ...]`
- Recompute data: `python -m kkt_pep.sweeps [name] [--quick] [--force]`
- Web page data (docs/data/*.js) after any data change: `python -m kkt_pep.web`
- Local env with MOSEK: conda env `PEP` (`.../miniconda3/envs/PEP/python.exe`), or `environment.yml`
- Force the open-source solver: `KKT_PEP_SOLVER=CLARABEL`

## Conventions
- Names follow the paper symbols (`L_A`, `L_B`, `mu_Q`, `L_Q`, `c_N`, `W_x`); docstrings cite the equation they implement.
- Paper figures: one standalone plot per PDF, no title, legend inside, transparent; use `kkt_pep.style`.
- Data in `data/<sweep>/` is generated: change `sweeps.py`, rerun, never edit by hand.
- Strip notebook outputs before committing (`nbstripout KKT_PEP_explore.ipynb`).
