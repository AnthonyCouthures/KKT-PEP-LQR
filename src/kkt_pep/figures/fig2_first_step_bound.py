"""Fig. 2: worst-case first-step amplification max ||x_1||^2 / ||x_0||^2 vs the horizon N.

A in L_{L_A} for L_A in {0.9, 0.95, 1}, B in L_1, Q = S = I, R = I.
Markers: SDP (sweep "first_step"). Lines: Theorem 2. Dashed: open-loop ceiling L_A^2.
"""
from matplotlib.lines import Line2D

from ..closed_forms import first_step_amplification
from ..data import column, load_summary
from ..style import COLORS, legend_key, new_figure, save

NAME = "fig_inflation_bound"
SWEEP = "first_step"
LA_COLORS = {1.0: COLORS["red"], 0.95: COLORS["orange"], 0.9: COLORS["blue"]}


def draw():
    fig, ax = new_figure()
    ax.axhspan(1.0, 3.35, color="0.94", zorder=0)                          # ||x_1|| > ||x_0||
    ax.text(16.3, 3.22, r"$\|x_1\| > \|x_0\|$", ha="right", va="top", fontsize=6.5, color="0.45")
    for L_A, col in LA_COLORS.items():
        rows = load_summary(SWEEP, L_A=L_A)
        Ns = [int(n) for n in column(rows, "N")]
        ax.plot(Ns, [first_step_amplification(N, L_A) for N in Ns], "-", color=col, lw=1.2)
        ax.plot(Ns, column(rows, "value"), "o", color=col, ms=3.5, mfc="white", mew=0.9)
        if L_A < 1:
            ax.axhline(L_A ** 2, color=col, lw=0.8, ls="--")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")

    # first horizon where the closed loop beats the initial norm for L_A = 0.9
    N_cross = next(N for N in range(1, 17) if first_step_amplification(N, 0.9) > 1)
    v = first_step_amplification(N_cross, 0.9)
    ax.plot(N_cross, v, "o", color=COLORS["blue"], ms=4.5)
    ax.plot([N_cross, N_cross], [0.62, v], ":", color=COLORS["blue"], lw=0.8)
    ax.text(N_cross + 0.25, 0.64, rf"$L_A = 0.9$ crosses at $N = {N_cross}$", fontsize=6.5,
            color=COLORS["blue"], ha="left", va="center")

    colors = [Line2D([], [], color=c, lw=1.2, label=f"$L_A = {L:g}$") for L, c in LA_COLORS.items()]
    key = legend_key([("none", "o", "SDP"), ("-", None, "Thm. 2 bound"),
                      ("--", None, r"$L_A^2$ (no input)"), (":", None, r"$\|x_1\| = \|x_0\|$")])
    blank = Line2D([], [], ls="none", label=" ")
    ax.legend(handles=colors + [blank] + key, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.6)
    ax.set_xlim(0.5, 16.5)
    ax.set_ylim(0.55, 3.35)
    ax.set_xlabel(r"LQR horizon $N$")
    ax.set_ylabel(r"$\max\,\|x_1\|^2 / \|x_0\|^2$")
    return save(fig, NAME)
