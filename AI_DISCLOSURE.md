# Use of generative AI in this repository

This repository was written with an AI coding assistant. This file says which tool was used, what it did, what
the authors did, and how the result was checked. The research itself (problem statement, KKT-PEP formulation,
theorems, proofs and paper text) is the authors' work and is not covered here.

## Tool

* **Assistant:** Claude Code, Anthropic's coding agent, used in the Claude desktop app.
* **Model:** Claude Opus 5.5 (`claude-opus-5-5`).
* **When:** 7–8 December 2026, for the first release.
* **Traceability:** every commit the assistant wrote carries the trailer
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Starting point

The code is a port, not a new implementation. The assistant started from the paper draft and from the research
scripts behind it: the Gram-lifting SDPs, the examples, the sweeps and the figure scripts. Those prototypes were
written by A. Couthures with AI coding assistance (Claude Code and Gemini).

## What the assistant did

* **Design.** Proposed the layout of the repository: package, one script per figure, stored data, notebook, tests.
  A. Couthures approved it before any code was written.
* **Code.** Wrote the `kkt_pep` package, the figure scripts, the dashboards and notebook, and the tests. It ported
  the prototypes into one package: it removed duplicated code, named variables after the paper's symbols, and added
  docstrings that cite the equations.
* **Documentation.** Wrote the README, `CITATION.cff`, `.zenodo.json`, `environment.yml`, `CLAUDE.md` and the CI
  workflow.
* **Data and figures.** Ran every sweep in `data/` with MOSEK and drew every figure in `figures/` from that data.
* **Fixes, found while checking the results:**
  * The dashboards crashed under "Run All": widget messages redrew matplotlib figures from a second thread.
  * The rebuilt worst-case plants lagged the SDP value by up to 6e-4. The fix was an adaptive eigenvalue cutoff.
  * When MOSEK could not reach its tight tolerances, the code silently fell back to its defaults. On the horizon
    example this left the SDP value 1e-4 below Theorem 3.
* **Paper-versus-code checks.** Compared the numbers quoted in the paper with the code and reported each mismatch
  to the authors. Changes to the paper were made only at the authors' request.

## What the authors did

* Set the goals: reproducible figures, a live teaching interface, open access.
* Took the design decisions: a new repository, Jupyter and ipywidgets on Colab, Fig. 6 drawn from the SDP, and
  storing the worst-case plants and trajectories along with the bounds.
* Reviewed the results and the interface.
* Decided what changed in the paper.

The authors take full responsibility for the content of this repository.

## How the result was checked

The assistant's output was not taken on trust. Each claim below is checked by code in this repository.

* **KKT encoding.** `tests/test_kkt_encoding.py` checks that the encoding is exact on random plants, with no
  solver involved.
* **Closed forms.** Theorems 2 and 3 and the bounds of Proposition 2 are compared with the SDP in
  `tests/test_closed_forms.py`. Over the stored data, the SDP values match Theorems 2 and 3 to 3e-6.
* **Independent check of every worst case.** The explicit plant is rebuilt from the Gram matrices and the
  criterion is recomputed with the Riccati recursion. This plant is in the class, so its value is a certified
  lower bound. It agrees with the SDP value to 2e-6 (median) and 5e-5 (worst case) over the stored data.
* **Paper numbers.** The values quoted in the paper are tested against the stored data in
  `tests/test_paper_numbers.py`.
* **Figures.** Each figure was compared by eye with the corresponding figure of the paper.
* **Open-source solver.** The tests and the notebook run with Clarabel in continuous integration, so the results
  do not depend on MOSEK.
