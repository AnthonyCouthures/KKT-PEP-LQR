"""Fig. 7: worst-case change of the first input max ||u_0^(N) - u_0^(M)||^2 between
horizons N and M > N on the same plant (A in L_{L_A}, B in L_1, Q = S = R = I).

Markers: SDP (sweep "horizon"). Lines: closed form phi(N, M) of Theorem 3.
"""
import numpy as np
from matplotlib.lines import Line2D

from ..closed_forms import horizon_sensitivity
from ..data import load_summary
from ..style import COLORS, legend_key, new_figure, save

NAME = "fig_horizon_u0"
SWEEP = "horizon"
N_COLORS = {1: COLORS["blue"], 2: COLORS["green"], 4: COLORS["orange"], 8: COLORS["red"]}
LA_STYLE = {1.0: ("-", "o"), 0.9: ("--", "s")}


def draw():
    fig, ax = new_figure()
    for N, col in N_COLORS.items():
        for L_A, (ls, marker) in LA_STYLE.items():
            Ms = np.arange(N + 1, 33)
            ax.plot(Ms, [horizon_sensitivity(N, M, L_A) for M in Ms], ls, color=col, lw=1.1)
            rows = sorted(load_summary(SWEEP, N=N, L_A=L_A), key=lambda r: r["M"])
            ax.plot([r["M"] for r in rows], [r["value"] for r in rows], marker, color=col, ms=3, mfc="white", mew=0.8)
    hN = [Line2D([], [], color=c, lw=1.1, label=f"$N = {N}$") for N, c in N_COLORS.items()]
    key = legend_key([("none", "o", "SDP"), ("-", None, "$L_A = 1$"), ("--", None, "$L_A = 0.9$")])
    blank = Line2D([], [], ls="none", label=" ")
    order = [hN[0], hN[1], key[0], hN[2], hN[3], key[1], blank, blank, key[2]]   # columns: N | N | encoding
    ax.legend(handles=order, ncol=3, loc="lower right", columnspacing=0.6, handlelength=1.5, handletextpad=0.4,
              fontsize=6.5, borderaxespad=0.3)
    ax.set_yscale("log")
    ax.set_ylim(7e-5, 1.5e1)
    ax.set_xlim(1.2, 32.8)
    ax.set_xticks([2, 8, 16, 24, 32])
    ax.set_xlabel("Long horizon $M$")
    ax.set_ylabel(r"$\max\,\|u_0^{(N)}-u_0^{(M)}\|^2$")
    return save(fig, NAME)
