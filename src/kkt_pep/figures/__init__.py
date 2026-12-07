"""One module per paper figure (Fig. 1 is a TikZ diagram in the paper source).

Each module has NAME (the PDF name used in the paper), SWEEP (the data it reads
from data/<sweep>/) and draw(), which writes figures/<NAME>.pdf.
"""
from . import (
    fig2_first_step_bound,
    fig3_first_step_trajectory,
    fig4_ringing,
    fig5_anisotropic,
    fig6_anisotropic_geometry,
    fig7_horizon,
)

FIGURES = {
    "fig2": fig2_first_step_bound,
    "fig3": fig3_first_step_trajectory,
    "fig4": fig4_ringing,
    "fig5": fig5_anisotropic,
    "fig6": fig6_anisotropic_geometry,
    "fig7": fig7_horizon,
}
