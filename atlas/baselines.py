"""Factory for the non-QPE rows in matrix.csv. Run from the repository root."""
from .baseline_operators import (Packed, SparseOperator, ExteriorGraph, TNP,
                                 LearnedCondensation, GlobalGaussian)
from .baseline_experts import CoarseDA, Historical, Pressure


COMMON = ("DeepONet", "MIMONet", "FNO", "CNO", "GINO", "Transolver",
          "TNP", "GlobalGaussian", "LearnedCondensation")
EXPERTS = {"AR": ("PanelDirect", "PressureGF"), "Lake": ("LakeDirect", "ClimateRidge"),
           "LDC": ("RotationDirect",), "HX": ("ReflectionDirect", "IDWRidge"),
           "CY": ("MGN_history",), "EL": ("XGAOT",), "PO": ("XRIGNO",),
           "Darcy": ("CoarseDA",), "Transport": ("CoarseDA",)}


def build(name, task, config="B", train=None):
    if name in COMMON:
        ctor = {"TNP": TNP, "GlobalGaussian": GlobalGaussian,
                "LearnedCondensation": LearnedCondensation}.get(name)
        return Packed(ctor() if ctor else SparseOperator(name))
    if name not in EXPERTS.get(task, ()):
        raise ValueError(f"unknown method or incorrect task: {task}/{name}")
    if name in ("MGN_history", "XGAOT", "XRIGNO"):
        return Packed(ExteriorGraph(name))
    if name in ("PanelDirect", "PressureGF"):
        return Pressure(name, train)
    if name == "CoarseDA":
        return CoarseDA(task, config)
    return Historical(name, task, config, train)
