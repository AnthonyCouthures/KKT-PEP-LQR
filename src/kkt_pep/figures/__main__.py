"""Draw the paper figures. Run from the repository root:

    python -m kkt_pep.figures                     # Figs. 2-7 from the cached data (seconds)
    python -m kkt_pep.figures fig4 fig7           # some figures only
    python -m kkt_pep.figures --recompute         # first rerun the SDP sweeps they need
    python -m kkt_pep.figures --recompute --quick # small horizons only (curves are then partial)

PDFs are written to figures/ with the file names used in the paper source.
"""
import argparse

from ..style import set_paper_style
from ..sweeps import SWEEPS, run_sweep
from . import FIGURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"figures to draw, among {', '.join(FIGURES)} (default: all)")
    parser.add_argument("--recompute", action="store_true", help="rerun the SDP sweeps first (--force)")
    parser.add_argument("--quick", action="store_true", help="with --recompute: small horizons only")
    parser.add_argument("--solver", default=None, help="cvxpy solver name (default: MOSEK if licensed, else CLARABEL)")
    parser.add_argument("--no-tex", action="store_true", help="render text with mathtext even if LaTeX is available")
    args = parser.parse_args()
    unknown = set(args.names) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figure(s): {', '.join(sorted(unknown))}")
    modules = [FIGURES[n] for n in args.names or FIGURES]

    if args.recompute:
        for sweep in dict.fromkeys(m.SWEEP for m in modules):
            run_sweep(SWEEPS[sweep], quick=args.quick, force=True, solver=args.solver)
    set_paper_style(use_tex=False if args.no_tex else "auto")
    for module in modules:
        print(f"{module.__name__.rsplit('.', 1)[-1]:28s} -> {module.draw()}")


if __name__ == "__main__":
    main()
