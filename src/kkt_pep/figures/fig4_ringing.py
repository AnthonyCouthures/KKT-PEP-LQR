"""Fig. 4: worst-case actuator ringing max sum_t ||u_{t+1} - u_t||^2 vs the actuator bound L_B.

A in L_1, Q = S = R = I, N in {2, 4, 6, 8}. Solid: SDP over all dimensions.
Dotted: best scalar plant n = m = 1 (sweep "ringing").
"""
import numpy as np

from ..data import column, load_summary
from ..style import COLORS, new_figure, save

NAME = "fig_ringing_LB"
SWEEP = "ringing"
N_COLORS = {2: COLORS["green"], 4: COLORS["orange"], 6: COLORS["purple"], 8: COLORS["red"]}


def draw():
    fig, ax = new_figure()
    for N, col in N_COLORS.items():
        rows = sorted(load_summary(SWEEP, N=N), key=lambda r: r["L_B"])
        L_B = np.r_[0.0, column(rows, "L_B")]                      # B = 0 gives u = 0: no ringing
        ax.plot(L_B, np.r_[0.0, column(rows, "value")], "-", color=col, lw=1.2, label=f"$N = {N}$")
        ax.plot(L_B, np.r_[0.0, column(rows, "scalar")], ":", color=col, lw=1.2)
    ax.plot([], [], "k-", lw=1.2, label="SDP")
    ax.plot([], [], "k:", lw=1.2, label="Scalar")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.2, 6.4)
    ax.set_xlabel(r"Actuator bound $L_B$")
    ax.set_ylabel(r"$\max\,\sum_i \|u_{i+1}-u_i\|^2$")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 1.88 / 6.6), ncol=3, columnspacing=0.8,
              handlelength=1.5, fontsize=6.5)
    return save(fig, NAME)
