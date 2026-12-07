"""Fig. 5: worst-case relative state energy inflation Phi_aniso vs the horizon N.

L_A = L_B = r = 1, mu_Q = 1, L_Q = kappa_Q in {2, 5, 10}. Markers: SDP (sweep
"anisotropic"). Solid: delay-line lower bound (20). Dotted: upper bound (19).
"""
import numpy as np
from matplotlib.lines import Line2D

from ..closed_forms import anisotropic_delay_line, anisotropic_upper_bound
from ..data import column, load_summary
from ..style import COLORS, new_figure, save

NAME = "fig_IVB_phi_vs_N"
SWEEP = "anisotropic"
KAPPAS = {2.0: COLORS["blue"], 5.0: COLORS["green"], 10.0: COLORS["red"]}
LABEL_Y = {2.0: 0.42, 5.0: 0.65, 10.0: 1.73}     # height of the kappa_Q labels


def draw():
    fig, ax = new_figure()
    Ns = np.linspace(1, 20, 200)
    for k, col in KAPPAS.items():
        ax.axhline(anisotropic_upper_bound(1.0, k), color=col, ls=":", lw=0.8)
        ax.plot(Ns, [anisotropic_delay_line(N, 1.0, k) for N in Ns], "-", color=col, lw=1.0)
        rows = sorted(load_summary(SWEEP, L_Q=k), key=lambda r: r["N"])
        ax.plot(column(rows, "N"), column(rows, "value"), "o", color=col, ms=3.5, mfc="white", mew=0.9)
        ax.text(15, LABEL_Y[k], rf"$\kappa_Q = {k:g}$", color=col, fontsize=7, ha="left", va="center")
    ax.axhline(0, color="k", lw=0.8)
    ax.text(20, -0.06, r"Isotropic tuning ($Q = S = L_Q I_n$): no increase", ha="right", va="top", fontsize=6.5)
    key = [Line2D([], [], color="k", ls="none", marker="o", ms=3.5, mfc="white", mew=0.9, label="Exact SDP"),
           Line2D([], [], color="k", lw=1.0, label="Delay-line lower bound"),
           Line2D([], [], color="k", lw=0.8, ls=":", label=r"Upper bound $(\kappa_Q - 1)/4$")]
    ax.legend(handles=[key[0], key[1], key[2]], loc="upper center", ncol=2, fontsize=6.5, handlelength=1.8,
              columnspacing=1.0)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(-0.35, 3.1)
    ax.set_xlabel(r"Horizon $N$")
    ax.set_ylabel(r"Extra state energy $\Phi_{\mathrm{aniso}}$")
    return save(fig, NAME)
