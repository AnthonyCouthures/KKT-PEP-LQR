# Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon LQR

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnthonyCouthures/KKT-PEP-LQR/blob/main/KKT_PEP_explore.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24981419.svg)](https://doi.org/10.5281/zenodo.24981419)
[![Explorer](https://img.shields.io/badge/explorer-in_the_browser-1d5fa8)](https://anthonycouthures.github.io/Simulations/KKT_PEP_Explorer.html)

Companion code of the paper **"Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon LQR"**
by Anthony Couthures, Gianluca Bianchin and Julien M. Hendrickx (ICTEAM, UCLouvain).

It does three things:

1. **Reproduces every figure** of the paper, from stored data in seconds or by re-solving every SDP.
2. **Lets you explore** the four examples in an interactive notebook. Each slider change solves the SDP again and shows the bound, the worst-case trajectories and the worst-case plant.
   A lighter [web page](https://anthonycouthures.github.io/Simulations/KKT_PEP_Explorer.html) shows the same examples from the stored results, with no installation
   (source in [`web/`](web/)).
3. **Publishes the worst cases themselves**: for every point of every figure, the explicit plant $(A^\*, B^\*)$, the initial state and the optimal LQR trajectories are stored as plain text.

## The idea in one paragraph

An LQR controller minimizes a quadratic cost, but designers also care about transients, input oscillations or the
effect of the horizon. Given a class of plants (for instance $\|A\|_2 \le L_A$, $\|B\|_2 \le L_B$, in any
dimension), how bad can the optimal finite-horizon trajectory get? Optimizing over the plant through the Riccati
recursion is a nonconvex problem. The paper replaces the recursion by the **linear KKT conditions** of the LQR problem,
replaces the unknown matrices by **operator interpolation conditions**, and lifts the trajectories to **Gram
matrices**. The worst case becomes one **convex SDP** (Theorem 1). Solving it returns the exact bound *and* a
worst-case plant, whose structure then guides the closed-form proofs (Theorems 2-3, Proposition 2).

## Getting started

**Option 1: Colab, nothing to install.** Click the badge above and run the cells.

**Option 2: local install** (Python 3.10 or newer):

```bash
git clone https://github.com/AnthonyCouthures/KKT-PEP-LQR.git
cd KKT-PEP-LQR
pip install -e .            # add ".[mosek]" for the MOSEK solver (free academic license)
jupyter lab KKT_PEP_explore.ipynb
```

**Option 3: exact environment of the paper**:

```bash
conda env create -f environment.yml
conda activate kkt-pep
pip install -e .
```

## Reproducing the figures

```bash
python -m kkt_pep.figures                    # Figs. 2-7 from the stored data in data/ (seconds)
python -m kkt_pep.figures --recompute        # re-solve every SDP first (about 1 h with MOSEK)
python -m kkt_pep.figures --recompute --quick  # small horizons only (minutes, fine with Clarabel)
python -m kkt_pep.figures fig4               # one figure
```

PDFs go to `figures/`, with the file names used in the paper source.

| Paper | Output | Code | Data |
|---|---|---|---|
| Fig. 1 | (TikZ diagram in the paper source) | | |
| Fig. 2 | `fig_inflation_bound.pdf` | [`figures/fig2_first_step_bound.py`](src/kkt_pep/figures/fig2_first_step_bound.py) | `data/first_step` |
| Fig. 3 | `fig_inflation_traj.pdf` | [`figures/fig3_first_step_trajectory.py`](src/kkt_pep/figures/fig3_first_step_trajectory.py) | `data/first_step` (N=8, L_A=0.95) |
| Fig. 4 | `fig_ringing_LB.pdf` | [`figures/fig4_ringing.py`](src/kkt_pep/figures/fig4_ringing.py) | `data/ringing` |
| Fig. 5 | `fig_IVB_phi_vs_N.pdf` | [`figures/fig5_anisotropic.py`](src/kkt_pep/figures/fig5_anisotropic.py) | `data/anisotropic` |
| Fig. 6 | `fig_IVB_mechanism.pdf` | [`figures/fig6_anisotropic_geometry.py`](src/kkt_pep/figures/fig6_anisotropic_geometry.py) | `data/anisotropic` (N=8, κ=10) |
| Fig. 7 | `fig_horizon_u0.pdf` | [`figures/fig7_horizon.py`](src/kkt_pep/figures/fig7_horizon.py) | `data/horizon` |

The sweeps behind the data are defined in one place, [`sweeps.py`](src/kkt_pep/sweeps.py), and can be rerun alone:
`python -m kkt_pep.sweeps ringing`. An interrupted run resumes where it stopped.

## Web page

[`web/`](web/) holds a static page with the four examples and a "your own plant" calculator. It shows the
stored SDP solutions and computes the closed forms and the Riccati recursion in the browser, so it needs no
Python and can be hosted anywhere. It runs [online](https://anthonycouthures.github.io/Simulations/KKT_PEP_Explorer.html); open `web/index.html` to try it locally, and
see [`web/README.md`](web/README.md) to host it elsewhere. After recomputing data, refresh it with `python -m kkt_pep.web`.

## Using the code

```python
from kkt_pep import FirstStepAmplification

wc = FirstStepAmplification(N=4, L_A=1.0, L_B=1.0).solve()
wc.value            # 1.25: exact worst case of ||x_1||^2 / ||x_0||^2 over all dimensions
wc.closed_forms     # {'theorem_2': 1.25}
wc.verified         # 1.249998...: same criterion, recomputed with Riccati on the reconstructed plant
wc.plant.A, wc.plant.B, wc.x0, wc.trajectories["lqr"].x   # the worst case itself
```

| Example (Table I) | Class | Criterion | Closed form |
|---|---|---|---|
| Sec. IV-A | `FirstStepAmplification(N, L_A, L_B, q, r, s)` | $\|x_1\|^2/\|x_0\|^2$ | Theorem 2 |
| Sec. IV-B | `ActuatorRinging(N, L_A, L_B)` | $\sum_t \|u_{t+1}-u_t\|^2$ | (SDP only) |
| Sec. V-A | `AnisotropicTuning(N, L_Q, mu_Q, L_A, L_B, r)` | $\Phi_{\mathrm{aniso}}$, 2 coupled trajectories | Proposition 2 |
| Sec. V-B | `HorizonSensitivity(N, M, L_A, L_B)` | $\|u_0^{(N)}-u_0^{(M)}\|^2$, 2 coupled trajectories | Theorem 3 |

Every problem also evaluates its criterion on any plant you give it (`problem.criterion(plant, x0)`) and finds the
worst initial state of a fixed plant (`problem.worst_initial_state(plant)`).

### How the code follows the paper

| Module | Paper |
|---|---|
| [`kkt.py`](src/kkt_pep/kkt.py) | KKT system (4)-(6) of one LQR trajectory |
| [`operators.py`](src/kkt_pep/operators.py) | Interpolation conditions of Lemma 1 for $\mathcal{L}_L$ (9) and $\mathcal{S}_{\mu,L}$ (10) |
| [`gram.py`](src/kkt_pep/gram.py) | Gram lifting and KKT null space (12)-(14) |
| [`problems.py`](src/kkt_pep/problems.py) | SDP (15) of Theorem 1, Corollary 1, the four examples |
| [`reconstruct.py`](src/kkt_pep/reconstruct.py) | Worst-case plant from the Gram matrices (Sec. III-C) |
| [`lqr.py`](src/kkt_pep/lqr.py) | Riccati recursion (3), simulation, best scalar plant |
| [`closed_forms.py`](src/kkt_pep/closed_forms.py) | Eq. (16), Theorem 2, Proposition 2, Theorem 3 |
| [`dashboard.py`](src/kkt_pep/dashboard.py) | Interactive panels of the notebook |

## Stored data

Each folder `data/<sweep>/` holds two plain-text files:

* `summary.csv`: one row per SDP with the parameters, `value` ($\rho^\*$), `verified` (Riccati check on the
  reconstructed plant), the closed forms, `scalar` (best plant with $n = m = 1$), the dimensions `n`, `m` of the
  worst case, its norms, the solver and the solve time.
* `worst_cases.jsonl`: one JSON object per SDP with the same fields plus `plant` (`A`, `B`, and `Q`, `S` for
  anisotropic tuning), `x0`, `trajectories` (`x`, `u`, `p` of each LQR controller) and `open_loop`.

```python
from kkt_pep.data import load_worst_case
wc = load_worst_case("horizon", N=4, M=16, L_A=1.0)
```

## Solvers and accuracy

The SDPs are written with [CVXPY](https://www.cvxpy.org). The default solver is **MOSEK** when it is installed and
licensed, and otherwise the open-source **Clarabel**, which ships with CVXPY. Set `KKT_PEP_SOLVER=CLARABEL` to force
the open-source solver. The stored data were computed with MOSEK 11.2 (see `environment.yml`). Clarabel reproduces the
values to about $10^{-6}$ with the settings in [`solver.py`](src/kkt_pep/solver.py).

MOSEK is run with tolerances $10^{-12}$. When it cannot reach them (often on long horizons) it falls back to
$10^{-10}$, then $10^{-9}$, then its defaults. The `solver` column records which one was used (e.g. `MOSEK tol=1e-10`).

Each worst case is checked by rebuilding the plant from the Gram matrices and running the standard Riccati
recursion on it. The column `verified` is that value. The plant is in the class, so it is a certified lower bound:
the true worst case lies between `verified` and `value`. The Gram spectrum often decays smoothly, without a clear
rank gap, so the eigenvalue cutoff is adaptive: $10^{-5}$ (as in the paper), then $10^{-7}$ and $10^{-9}$ until
the two values agree to $10^{-6}$, keeping the best plant otherwise (column `cutoff`). Over the stored data the
relative gap is $2\cdot 10^{-6}$ (median) and at most $5\cdot 10^{-5}$ (ringing at $N = 2$ and very small $L_B$,
where the value itself is below $10^{-2}$). The SDP values match Theorems 2 and 3 to $3\cdot 10^{-6}$.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests check that the KKT encoding is exact on random plants (no solver involved), compare Theorems 2-3 and
Proposition 2 with the SDP, and check the numbers quoted in the paper against the stored data.

## Use of AI

The code was written with the AI coding assistant Claude Code (model Claude Opus 5.5), under the direction of the
authors. [`AI_DISCLOSURE.md`](AI_DISCLOSURE.md) says what the assistant did, what the authors did, and how the
results were checked.

## Citation

```bibtex
@article{couthures2026kktpep,
  title   = {Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon {LQR}},
  author  = {Couthures, Anthony and Bianchin, Gianluca and Hendrickx, Julien M.},
  year    = {2026},
  note    = {Code: https://doi.org/10.5281/zenodo.24981419}
}

@software{couthures2026kktpepcode,
  title     = {{KKT-PEP}: Performance Estimation Reveals Worst-Case Limitations of Finite-Horizon {LQR} (companion code)},
  author    = {Couthures, Anthony and Bianchin, Gianluca and Hendrickx, Julien M.},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24981419},
  url       = {https://github.com/AnthonyCouthures/KKT-PEP-LQR}
}
```

The DOI 10.5281/zenodo.24981419 always points to the latest version on [Zenodo](https://doi.org/10.5281/zenodo.24981419); each
release also has its own DOI, listed there. The venue and DOI of the paper will be added on publication.
`CITATION.cff` holds the same information.

## Acknowledgements

Supported by the "SIDDARTA" Concerted Research Action (ARC) granted by UCLouvain and by the "InterpoControl"
F.R.S.-FNRS research project (PDR).

## License

[MIT](LICENSE).
