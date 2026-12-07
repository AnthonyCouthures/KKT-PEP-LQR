"""Fig. 6: first control step on the reconstructed worst-case plant of Fig. 5
(kappa_Q = 10, mu_Q = 1, N = 8), drawn in the plane spanned by A* x0* and B* u_0.

Reads the stored SDP worst case of sweep "anisotropic". On that plant both
controllers act along the same direction B* u_0, and the plane is invariant under
Q*, so the picture is exact: the baseline (Q = I) picks a state near a Euclidean
circle, the tuned controller (Q*) a state near a level set of x^T Q* x.
"""
import numpy as np
from matplotlib.patches import Circle, Ellipse

from ..data import load_worst_case
from ..style import COLORS, new_figure, save

NAME = "fig_IVB_mechanism"
SWEEP = "anisotropic"
N, KAPPA = 8, 10.0


def plane_coordinates(wc):
    """2D coordinates (heavy, light) of A* x0*, x_1^(I), x_1^(Q) and the Q*-weights of the plane."""
    y = wc.plant.A @ wc.x0
    x1_I, x1_Q = wc.trajectories["baseline"].x[1], wc.trajectories["tuned"].x[1]
    basis, _ = np.linalg.qr(np.column_stack([y, x1_Q - y]))       # plane {A* x0* + t B* u_0}
    weights, axes = np.linalg.eigh(basis.T @ wc.plant.Q @ basis)    # (light, heavy) weights of Q* in the plane
    axes = axes[:, ::-1]                                            # columns: heavy, light
    to2d = lambda v: axes.T @ (basis.T @ v) / np.linalg.norm(y)     # scale so ||A* x0*|| = 1
    signs = np.sign(to2d(y))
    signs[signs == 0] = 1
    pts = {k: signs * to2d(v) for k, v in (("y", y), ("I", x1_I), ("Q", x1_Q))}
    return pts, weights[::-1]


def draw():
    wc = load_worst_case(SWEEP, N=N, L_Q=KAPPA)
    pts, (heavy, light) = plane_coordinates(wc)
    y, xI, xQ = pts["y"], pts["I"], pts["Q"]

    fig, ax = new_figure()
    ax.grid(False)
    t = np.linspace(-3, 3, 2)
    d = (xQ - y) / np.linalg.norm(xQ - y)
    ax.plot(y[0] + t * d[0], y[1] + t * d[1], color=COLORS["gray"], lw=0.8, label=r"Reachable $x_1$")
    ax.add_patch(Circle((0, 0), np.linalg.norm(xI), fill=False, ls="--", lw=0.8, color=COLORS["blue"]))
    level = heavy * xQ[0] ** 2 + light * xQ[1] ** 2
    ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(level / heavy), 2 * np.sqrt(level / light), fill=False, ls="--",
                         lw=0.8, color=COLORS["red"]))
    for v, col, label in ((y, "k", r"$A^* x_0^*$ (no input)"),
                          (xI, COLORS["blue"], r"$x_1^{(I)}$ (baseline $I_n$)"),
                          (xQ, COLORS["red"], r"$x_1^{(Q)}$ (tuned $Q^*$)")):
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, shrinkA=0, shrinkB=0))
        ax.plot(*v, "o", ms=3, color=col, label=label)
    ax.plot([], [], ls="--", lw=0.8, color=COLORS["blue"], label=r"Level set of $\|x\|^2$")
    ax.plot([], [], ls="--", lw=0.8, color=COLORS["red"], label=r"Level set of $x^\top Q^* x$")
    ax.axhline(0, color="0.7", lw=0.5)
    ax.axvline(0, color="0.7", lw=0.5)
    r = np.linalg.norm(xI)
    ax.set_aspect("equal")
    ax.set_xlim(-r - 0.06, 1.62)
    ax.set_ylim(-r - 0.06, 1.1)
    ax.set_xlabel(r"Heavy direction (weight $L_Q$)")
    ax.set_ylabel(r"Light direction (weight $\mu_Q$)")
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 3, 0, 4, 5]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower right", fontsize=6.5, handlelength=1.6,
              borderaxespad=0.3)
    return save(fig, NAME)
