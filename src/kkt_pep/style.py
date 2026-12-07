"""Matplotlib style of the paper figures: one standalone plot per PDF, no title,
legend inside the axes, transparent background, one IEEE column wide."""
from __future__ import annotations

import io
import shutil
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .data import repo_folder

FIG_SIZE = (3.4, 2.2)    # inches, one IEEE column
FIG_DIR = repo_folder("figures")
COLORS = {"blue": "#006AA3", "green": "#5B9A64", "orange": "#FAA00F",
          "red": "#C1121F", "purple": "#6D4C94", "gray": "0.45"}


def _latex_works() -> bool:
    """True if matplotlib can render text with LaTeX and the newtxtext font."""
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    try:
        with mpl.rc_context({"text.usetex": True, "text.latex.preamble": r"\usepackage{newtxtext}"}):
            fig = Figure()
            fig.text(0.5, 0.5, r"Test $\varepsilon_A$")
            fig.savefig(io.BytesIO(), format="png")
        return True
    except Exception:  # noqa: BLE001 (any LaTeX failure means: use mathtext)
        return False


def set_paper_style(use_tex: bool | str = "auto") -> None:
    """Fonts and lines of the paper. use_tex="auto" uses LaTeX (newtxtext, as in the
    paper) when a working installation is found, matplotlib's mathtext otherwise."""
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "xtick.major.size": 3.5, "xtick.minor.size": 2.0, "xtick.major.width": 0.8, "xtick.minor.width": 0.6,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
        "grid.linewidth": 0.8, "grid.color": "lightgrey", "grid.linestyle": (0, (6, 2)),
        "axes.linewidth": 0.5, "axes.labelpad": 4.0, "axes.axisbelow": True, "axes.xmargin": 0,
    })
    if use_tex == "auto":
        use_tex = _latex_works()
    if use_tex:
        mpl.rcParams["text.usetex"] = True
        mpl.rcParams["text.latex.preamble"] = r"\usepackage{newtxtext}"


def new_figure():
    """One paper-sized axes with the grid on. A plain Figure, not a pyplot one, so that
    no other thread (Jupyter redraws pyplot figures) touches it while it is drawn."""
    fig = Figure(figsize=FIG_SIZE, dpi=300)
    ax = fig.subplots()
    ax.grid(True)
    return fig, ax


def legend_key(items: list[tuple[str, str | None, str]]) -> list[Line2D]:
    """Black legend entries explaining an encoding: [(linestyle, marker, label), ...]."""
    return [Line2D([], [], color="k", lw=1.1, ls=ls, marker=mk, ms=3.5, mfc="white", mew=0.9, label=label)
            for ls, mk, label in items]


def save(fig, name: str, folder: Path = FIG_DIR) -> Path:
    """Save figures/<name>.pdf (transparent, as included in the paper), a PNG preview
    in figures/png/ (not versioned)."""
    (folder / "png").mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", transparent=True,
                metadata={"CreationDate": None})        # no timestamp: redrawing changes nothing in git
    fig.savefig(folder / "png" / f"{name}.png", bbox_inches="tight", dpi=200)
    return path
