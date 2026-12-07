"""Interactive dashboards (ipywidgets) used by the notebook KKT_PEP_explore.ipynb.

Each slider change solves the SDP again (about a second for the horizons
allowed here) and redraws three panels:

1. the bound: the SDP value (star) against the closed form or the stored sweep,
2. the worst case in time: trajectories of the optimal LQR on the reconstructed plant,
3. the worst-case plant itself: the matrices [A* | B*].

    from kkt_pep.dashboard import dashboard
    dashboard("first_step")       # or "ringing", "anisotropic", "horizon", "own_plant"
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import ipywidgets as widgets
import matplotlib.style
import numpy as np
from IPython.display import HTML, clear_output, display
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from . import closed_forms as cf
from .data import load_summary
from .problems import ActuatorRinging, AnisotropicTuning, FirstStepAmplification, HorizonSensitivity, WorstCaseProblem
from .results import Plant, WorstCase

RED, BLUE, GRAY = "#C1121F", "#006AA3", "0.45"


def _screen_figure(**kwargs) -> Figure:
    """A figure for the screen. It is a plain Figure, not a pyplot one: ipykernel 7
    handles widget messages in another thread and pyplot redraws all its open figures
    there, which would race with this thread while it builds the figure."""
    return Figure(**kwargs)


def _screen_style():
    """Matplotlib's default style, whatever style the notebook set before (the paper
    style of the figure cell uses 7 pt fonts, too small on screen)."""
    return matplotlib.style.context(["default", {"text.usetex": False}])


def _slider(description, value, lo, hi, step, integer=False):
    cls = widgets.IntSlider if integer else widgets.FloatSlider
    return cls(value=value, min=lo, max=hi, step=step, description=description, continuous_update=False,
               style={"description_width": "70px"}, layout=widgets.Layout(width="320px"))


@dataclass
class Example:
    """One dashboard: its sliders, how to build the problem, and its two specific panels."""

    title: str
    sliders: Callable[[], dict]
    build: Callable[..., WorstCaseProblem]
    draw_bound: Callable[[Axes, dict, WorstCase], None]
    draw_time: Callable[[Axes, WorstCase], None]


# --------------------------------------------------------------------- panel 1: the bound
def _bound_first_step(ax, p, wc):
    Ns = np.arange(1, 17)
    ax.plot(Ns, [cf.first_step_amplification(N, p["L_A"], p["L_B"], r=p["r"]) for N in Ns], "-", color=BLUE,
            label="Theorem 2")
    ax.axhline(p["L_A"] ** 2, ls="--", color=GRAY, lw=0.8, label="$L_A^2$ (no input)")
    ax.axhline(1.0, ls=":", color="k", lw=0.8)
    ax.plot(p["N"], wc.value, "*", ms=13, color=RED, label="SDP (this $N$)")
    ax.set(xlabel="horizon $N$", ylabel=r"max $\|x_1\|^2/\|x_0\|^2$")


def _bound_ringing(ax, p, wc):
    try:
        rows = sorted(load_summary("ringing", N=p["N"], L_A=p["L_A"]), key=lambda r: r["L_B"])
    except FileNotFoundError:
        rows = []
    if rows:
        ax.plot([r["L_B"] for r in rows], [r["value"] for r in rows], "-", color=BLUE, label="stored SDP sweep")
        ax.plot([r["L_B"] for r in rows], [r["scalar"] for r in rows], ":", color=BLUE, label="best scalar plant")
    else:
        ax.text(0.5, 0.5, "no stored sweep for this (N, $L_A$)", transform=ax.transAxes, ha="center", color=GRAY)
    ax.plot(p["L_B"], wc.value, "*", ms=13, color=RED, label="SDP (this $L_B$)")
    ax.set(xlabel="actuator bound $L_B$", ylabel=r"max $\sum_t\|u_{t+1}-u_t\|^2$")


def _bound_anisotropic(ax, p, wc):
    Ns = np.arange(1, 21)
    ax.plot(Ns, [cf.anisotropic_delay_line(N, p["mu_Q"], p["L_Q"], p["L_B"]) for N in Ns], "-", color=BLUE,
            label="delay line (20), lower")
    ax.axhline(cf.anisotropic_upper_bound(p["mu_Q"], p["L_Q"]), ls=":", color=BLUE, label="bound (19), upper")
    ax.plot(p["N"], wc.value, "*", ms=13, color=RED, label="SDP (this $N$)")
    ax.set(xlabel="horizon $N$", ylabel=r"max $\Phi_{\mathrm{aniso}}$")


def _bound_horizon(ax, p, wc):
    Ms = np.arange(p["N"] + 1, 33)
    ax.plot(Ms, [cf.horizon_sensitivity(p["N"], M, p["L_A"]) for M in Ms], "-", color=BLUE,
            label=r"Theorem 3 $\varphi(N,M)$")
    ax.plot(p["M"], wc.value, "*", ms=13, color=RED, label="SDP (this $M$)")
    b = cf.horizon_actuator_norm(p["N"], p["M"], p["L_A"])
    ax.set_title(f"tight when $L_B \\geq b = {b:.3f}$", fontsize=9)
    ax.set(xlabel="long horizon $M$", ylabel=r"max $\|u_0^{(N)}-u_0^{(M)}\|^2$")


# --------------------------------------------------------------------- panel 2: the worst case in time
def _time_first_step(ax, wc):
    x = wc.trajectories["lqr"].x
    ax.plot(np.linalg.norm(x, axis=1), "o-", color=RED, label=f"optimal LQR, $J^*={wc.trajectories['lqr'].cost:.2f}$")
    ax.plot(np.linalg.norm(wc.open_loop, axis=1), "s--", color=GRAY, mfc="white", label="no input")
    ax.axhline(np.linalg.norm(x[0]), ls=":", color="k", lw=0.8)
    ax.set(xlabel="time step $t$", ylabel=r"$\|x_t\|$")


def _along_first(u):
    """Signed component of each u_t along u_0 (shows sign alternation)."""
    d = u[0] / max(np.linalg.norm(u[0]), 1e-300)
    return u @ d


def _time_ringing(ax, wc):
    u = wc.trajectories["lqr"].u
    ax.plot(_along_first(u), "o-", color=RED, label="$u_t$ along $u_0$")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="time step $t$", ylabel="input")


def _time_anisotropic(ax, wc):
    for key, col, label in (("tuned", RED, "tuned $(Q^*, S^*)$"), ("baseline", BLUE, "baseline $(I, I)$")):
        ax.plot(np.sum(wc.trajectories[key].x ** 2, axis=1), "o-", color=col, label=label)
    ax.set(xlabel="time step $t$", ylabel=r"$\|x_t\|^2$")


def _time_horizon(ax, wc):
    uN, uM = wc.trajectories["horizon_N"].u, wc.trajectories["horizon_M"].u
    d = uM[0] / max(np.linalg.norm(uM[0]), 1e-300)
    ax.plot(uM @ d, "s--", color=BLUE, mfc="white", label=f"horizon $M={len(uM)}$")
    ax.plot(uN @ d, "o-", color=RED, label=f"horizon $N={len(uN)}$")
    ax.set(xlabel="time step $t$", ylabel="input along $u_0^{(M)}$")


# --------------------------------------------------------------------- panel 3: the plant
def _draw_plant(ax, plant: Plant):
    AB = np.hstack([plant.A, plant.B])
    vmax = max(np.abs(AB).max(), 1e-12)
    im = ax.imshow(AB, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.axvline(plant.n - 0.5, color="k", lw=1.5)
    ax.set_title(f"$[A^* \\mid B^*]$,  n = {plant.n},  m = {plant.m}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


EXAMPLES = {
    "first_step": Example(
        "Sec. IV-A: first-step state amplification  max ||x_1||^2 / ||x_0||^2",
        lambda: dict(N=_slider("N", 4, 1, 12, 1, True), L_A=_slider("L_A", 1.0, 0.5, 1.3, 0.05),
                     L_B=_slider("L_B", 1.0, 0.1, 2.0, 0.05), r=_slider("r", 1.0, 0.1, 5.0, 0.1)),
        lambda N, L_A, L_B, r: FirstStepAmplification(N=N, L_A=L_A, L_B=L_B, r=r),
        _bound_first_step, _time_first_step),
    "ringing": Example(
        "Sec. IV-B: actuator ringing  max sum_t ||u_{t+1} - u_t||^2 / ||x_0||^2",
        lambda: dict(N=_slider("N", 4, 2, 10, 1, True), L_A=_slider("L_A", 1.0, 0.5, 1.3, 0.05),
                     L_B=_slider("L_B", 0.4, 0.025, 1.5, 0.025)),
        lambda N, L_A, L_B: ActuatorRinging(N=N, L_A=L_A, L_B=L_B),
        _bound_ringing, _time_ringing),
    "anisotropic": Example(
        "Sec. V-A: anisotropic tuning  max extra state energy Phi_aniso",
        lambda: dict(N=_slider("N", 2, 1, 8, 1, True), L_Q=_slider("L_Q", 10.0, 1.0, 20.0, 0.5),
                     mu_Q=_slider("mu_Q", 1.0, 1.0, 20.0, 0.5), L_B=_slider("L_B", 1.0, 0.1, 2.0, 0.05)),
        lambda N, L_Q, mu_Q, L_B: AnisotropicTuning(N=N, L_Q=L_Q, mu_Q=min(mu_Q, L_Q), L_B=L_B),
        _bound_anisotropic, _time_anisotropic),
    "horizon": Example(
        "Sec. V-B: horizon sensitivity  max ||u_0^(N) - u_0^(M)||^2 / ||x_0||^2",
        lambda: dict(N=_slider("N", 2, 1, 6, 1, True), M=_slider("M", 6, 2, 12, 1, True),
                     L_A=_slider("L_A", 1.0, 0.5, 1.3, 0.05), L_B=_slider("L_B", 1.0, 0.05, 2.0, 0.05)),
        lambda N, M, L_A, L_B: HorizonSensitivity(N=N, M=max(M, N + 1), L_A=L_A, L_B=L_B),
        _bound_horizon, _time_horizon),
}


def _summary(wc: WorstCase, problem: WorstCaseProblem, seconds: float) -> str:
    closed = "".join(f"<li>{k.replace('_', ' ')}: <b>{v:.6f}</b></li>" for k, v in wc.closed_forms.items())
    return (f"<ul style='margin:0'><li>exact worst case (SDP) &rho;* = <b>{wc.value:.6f}</b> "
            f"&nbsp; ({wc.solver}, {seconds:.2f} s)</li>"
            f"<li>check on the reconstructed plant (Riccati): {wc.verified:.6f}</li>{closed}"
            f"<li>worst plant: n = {wc.plant.n}, m = {wc.plant.m}, ||A*|| = {np.linalg.norm(wc.plant.A, 2):.3f}, "
            f"||B*|| = {np.linalg.norm(wc.plant.B, 2):.3f}</li></ul>")


def dashboard(name: str) -> widgets.Widget:
    """Interactive dashboard of one example: "first_step", "ringing", "anisotropic", "horizon"
    or "own_plant" (evaluate your own (A, B) against the worst case of its class)."""
    if name == "own_plant":
        return own_plant_dashboard()
    ex = EXAMPLES[name]
    sliders = ex.sliders()

    def update(**params):
        t0 = time.perf_counter()
        problem = ex.build(**params)
        wc = problem.solve()
        display(HTML(_summary(wc, problem, time.perf_counter() - t0)))
        with _screen_style():
            fig = _screen_figure(figsize=(12, 3.4), dpi=80)
            axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]})
            ex.draw_bound(axes[0], params, wc)
            ex.draw_time(axes[1], wc)
            _draw_plant(axes[2], wc.plant)
            for ax in axes[:2]:
                ax.grid(True, alpha=0.4)
                ax.legend(fontsize=8)
            fig.tight_layout()
            display(fig)

    # Redraw only when a value really changes: the browser rounds a slider value to its
    # step (0.025 + 15 * 0.025 = 0.4000000000000001 becomes 0.4) and sends it back, and
    # that echo must not solve the SDP a second time.
    out = widgets.Output()
    shown = {}

    def refresh(_change=None):
        params = {k: w.value for k, w in sliders.items()}
        key = tuple(round(float(v), 9) for v in params.values())
        if shown.get("key") == key:
            return
        shown["key"] = key
        with out:
            clear_output(wait=True)
            update(**params)

    for w in sliders.values():
        w.observe(refresh, "value")
    refresh()
    header = widgets.HTML(f"<b>{ex.title}</b>")
    controls = widgets.HBox(list(sliders.values()), layout=widgets.Layout(flex_flow="row wrap"))
    return widgets.VBox([header, controls, out])


# --------------------------------------------------------------------- your own plant
def _parse_matrix(text: str) -> np.ndarray:
    """'1 0.5; 0 1' -> 2x2 array (rows separated by ';' or new lines)."""
    rows = [r for r in text.replace(";", "\n").splitlines() if r.strip()]
    return np.array([[float(v) for v in r.replace(",", " ").split()] for r in rows])


def own_plant_dashboard() -> widgets.Widget:
    """Type a plant (A, B): its worst initial state for a criterion, against the
    worst case over the whole class ||A|| <= ||A||_2, ||B|| <= ||B||_2."""
    def matrix_box(value, name, width):
        return widgets.Textarea(value=value, description=name, layout=widgets.Layout(width=width, height="80px"))

    A_box, B_box = matrix_box("0.9 0.5\n0 0.8", "A", "220px"), matrix_box("0\n1", "B", "160px")
    kind = widgets.Dropdown(options=[("first-step amplification", "first_step"), ("actuator ringing", "ringing"),
                                     ("horizon sensitivity (M = N + 4)", "horizon")], description="criterion")
    N = _slider("N", 4, 2, 10, 1, True)
    button = widgets.Button(description="Evaluate", button_style="primary")
    out = widgets.Output()

    def evaluate(_):
        out.clear_output()
        with out:
            try:
                A, B = _parse_matrix(A_box.value), _parse_matrix(B_box.value)
                if A.shape[0] != A.shape[1] or B.shape[0] != A.shape[0]:
                    raise ValueError(f"A must be square and B must have {A.shape[0]} rows")
            except ValueError as err:
                print("Could not read the matrices:", err)
                return
            L_A, L_B = np.linalg.norm(A, 2), np.linalg.norm(B, 2)
            build = {"first_step": lambda: FirstStepAmplification(N=N.value, L_A=L_A, L_B=L_B),
                     "ringing": lambda: ActuatorRinging(N=N.value, L_A=L_A, L_B=L_B),
                     "horizon": lambda: HorizonSensitivity(N=N.value, M=N.value + 4, L_A=L_A, L_B=L_B)}[kind.value]
            problem = build()
            value, x0 = problem.worst_initial_state(Plant(A, B))
            wc = problem.solve()
            display(HTML(f"<ul style='margin:0'><li>your plant, worst x0: <b>{value:.6f}</b></li>"
                         f"<li>worst plant of the class ||A|| &le; {L_A:.3f}, ||B|| &le; {L_B:.3f}, "
                         f"all dimensions (SDP): <b>{wc.value:.6f}</b></li>"
                         f"<li>your plant reaches {100 * value / max(wc.value, 1e-300):.1f}% "
                         f"of the class worst case</li></ul>"))
            yours = problem.simulate(Plant(A, B), x0)
            with _screen_style():
                fig = _screen_figure(figsize=(9, 3.2), dpi=80)
                axes = fig.subplots(1, 2)
                for ax, trajs, title in ((axes[0], yours, "your plant, worst $x_0$"),
                                         (axes[1], wc.trajectories, "worst plant of the class")):
                    for key, t in trajs.items():
                        ax.plot(np.linalg.norm(t.x, axis=1), "o-", label=f"$\\|x_t\\|$ ({key})")
                    ax.set(title=title, xlabel="time step $t$")
                    ax.grid(True, alpha=0.4)
                    ax.legend(fontsize=8)
                fig.tight_layout()
                display(fig)

    button.on_click(evaluate)
    return widgets.VBox([widgets.HTML("<b>Your own plant against the worst case of its class</b>"),
                         widgets.HBox([A_box, B_box, widgets.VBox([kind, N, button])]), out])
