"""Fig. 3: state norms ||x_t|| on the reconstructed worst-case plant (L_A = 0.95, N = 8),
optimal LQR vs no input, with the kernel-shift schematic of Lemma 2 as an inset.

Reads the stored worst case of sweep "first_step" (no SDP is solved here).
"""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

from ..data import load_worst_case
from ..lqr import quadratic_cost
from ..style import COLORS, new_figure, save

NAME = "fig_inflation_traj"
SWEEP = "first_step"
N, L_A = 8, 0.95


def draw_kernel_shift(axi) -> None:
    """Delay line w = e_2 -> e_3 -> ... -> e_N and dead-beat mode v_ker (Lemma 2), in data units."""
    r, fs = 0.5, 6
    red, blue = COLORS["red"], COLORS["blue"]

    def arrow(a, b, col="k"):
        axi.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=5,
                                                         shrinkA=0, shrinkB=0))

    def node(x, y, s, col="k", size=fs):
        axi.add_patch(Circle((x, y), r, fill=True, fc="white", ec=col, lw=0.6))
        axi.text(x, y, s, ha="center", va="center", fontsize=size, color=col)

    yw, yv, yc = 2.2, 0.8, 1.5                    # rows: delay line (w), dead-beat (v_ker), centre
    xe1, xV, bw = 0.45, 2.6, 0.78                 # e_1, centre and half-width of the box V
    node(xe1, yc, "$e_1$")
    axi.add_patch(FancyBboxPatch((xV - bw, yv - 0.71), 2 * bw, yw - yv + 1.42,
                                 boxstyle="round,pad=0,rounding_size=0.15", fill=False, ls="--", lw=0.5, ec="k"))
    axi.text(xV, yw + 0.75, r"$\mathcal{V}$", ha="center", va="bottom", fontsize=fs)
    node(xV, yw, "$w$", red)
    node(xV, yv, r"$v_{\ker}$", blue, size=5.5)
    arrow((xe1 + r, yc), (xV - bw, yc))
    axi.text(0.5 * (xe1 + r + xV - bw), yc + 0.08, "$A^*$", ha="center", va="bottom", fontsize=fs)
    arrow((xV - bw - 0.45, 0.35), (xV - bw, 0.35))
    axi.text(xV - bw - 0.5, 0.35, "$B^* u_0$", ha="right", va="center", fontsize=fs)
    x4, xd, xN = 4.75, 5.95, 7.15                  # delay line
    arrow((xV + r, yw), (x4 - r, yw), red)
    axi.text(0.5 * (xV + bw + x4 - r), yw + 0.2, "$L_A$", ha="center", va="bottom", fontsize=fs, color=red)
    node(x4, yw, "$e_3$")
    arrow((x4 + r, yw), (xd - 0.3, yw))
    axi.text(xd, yw, r"$\cdot\!\cdot\!\cdot$", ha="center", va="center", fontsize=fs)
    arrow((xd + 0.3, yw), (xN - r, yw))
    node(xN, yw, "$e_N$")
    axi.text(0.5 * (x4 + xN), yw + 0.7, r"delay line, cost $c_N$", ha="center", va="bottom", fontsize=fs, color=red)
    arrow((xV + r, yv), (4.3, yv), blue)                           # dead-beat mode
    axi.text(0.5 * (xV + bw + 4.3), yv + 0.1, "$0$", ha="center", va="bottom", fontsize=fs, color=blue)
    axi.plot(4.35, yv, "o", ms=2, color=blue)
    axi.text(4.6, yv, r"dead-beat, cost $1$", ha="left", va="center", fontsize=fs, color=blue)
    x0, x1, y0, y1 = -0.45, 7.9, -0.2, 3.85
    # opaque background drawn as a patch: savefig(transparent=True) clears the inset background
    axi.add_patch(FancyBboxPatch((x0 + 0.08, y0 + 0.08), x1 - x0 - 0.16, y1 - y0 - 0.16,
                                 boxstyle="round,pad=0,rounding_size=0.2", fc="white", ec="0.55", lw=0.5,
                                 zorder=-10, clip_on=False))
    axi.set_xlim(x0, x1)
    axi.set_ylim(y0, y1)
    axi.set_aspect("equal")
    axi.axis("off")


def draw():
    wc = load_worst_case(SWEEP, N=N, L_A=L_A)
    lqr, xo = wc.trajectories["lqr"], wc.open_loop
    J, J_open = lqr.cost, quadratic_cost(xo, np.zeros_like(lqr.u))
    nx, no = np.linalg.norm(lqr.x, axis=1), np.linalg.norm(xo, axis=1)
    t = np.arange(N + 1)

    fig, ax = new_figure()
    ax.plot(t, nx, "o-", color=COLORS["red"], lw=1.2, ms=3.5, label=rf"Optimal LQR ($J^* = {J:.2f}$)")
    ax.plot(t, no, "s--", color=COLORS["gray"], lw=1.0, ms=3, mfc="white",
            label=rf"No input ($J_{{\mathrm{{open}}}} = {J_open:.2f}$)")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    lo, hi = min(nx.min(), no.min()), max(nx[1], 1.0)
    ax.annotate(rf"$\|x_1\| = {nx[1]:.2f} > \|x_0\|$", xy=(1, nx[1]), xytext=(0.25, hi + 0.1 * (hi - lo)),
                fontsize=6.5, color=COLORS["red"], ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=COLORS["red"], lw=0.7, mutation_scale=6, shrinkB=2))
    ax.annotate(r"$v_{\ker}$ cleared", xy=(1.55, nx[1] - 0.55 * (nx[1] - nx[2])),
                xytext=(0.15, nx[1] + 0.25 * (nx[1] - nx[2]) - 0.75 * (nx[1] - lo)),
                fontsize=6.5, color=COLORS["red"], ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=COLORS["red"], lw=0.7, mutation_scale=6, shrinkB=1))
    ax.set_xlim(-0.15, N + 0.15)
    ax.set_ylim(0, hi + 0.45 * (hi - lo))                            # room for the legend and the inset
    draw_kernel_shift(ax.inset_axes([0.415, 0.55, 0.575, 0.43]))
    ax.set_xlabel("Time step $t$")
    ax.set_ylabel(r"$\|x_t\|$")
    ax.legend(loc="lower right")
    return save(fig, NAME)
