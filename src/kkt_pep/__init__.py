"""Exact worst-case analysis of finite-horizon LQR via Performance Estimation (KKT-PEP).

Companion code of the paper by A. Couthures, G. Bianchin and J. M. Hendrickx.

Main entry points:
    problems      the four examples of the paper (FirstStepAmplification, ActuatorRinging,
                  AnisotropicTuning, HorizonSensitivity); ``.solve()`` returns a WorstCase
    closed_forms  Theorems 2-3 and Proposition 2
    data          cached sweeps and worst-case realizations used for the figures
"""
from .problems import ActuatorRinging, AnisotropicTuning, FirstStepAmplification, HorizonSensitivity, make_problem
from .results import Plant, WorstCase

__version__ = "1.0.0"

__all__ = ["FirstStepAmplification", "ActuatorRinging", "AnisotropicTuning", "HorizonSensitivity",
           "make_problem", "Plant", "WorstCase", "__version__"]
