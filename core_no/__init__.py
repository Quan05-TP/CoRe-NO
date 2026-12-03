"""CoRe-NO: Conservative Regime-Switching and Support-Gated Neural Operators."""
from .support_gate import audit_gate_reliability, calibrate_risk, james_stein_gate, DEFAULT_GATE, add_gate_arguments, gate_config
from .support_gate import RegularizedMahalanobisSupportGate, SafeInvariantStaticEncoder
from .models import (
    bounded_simplex_grid, CoReNO,
    TCNBaseline,
    MambaSSMBaseline,
    DeepONetBaseline,
    FNO1DBaseline,
    PatchTSTBaseline,
    PGNNPhysicsLossBaseline,
    LocalizedFNOBaseline,
    OperatorProbConservBaseline,
    APHYNITYHybridBaseline,
    make_model,
    interp_1d_uniform,
    trapezoidal_weights,
)
from .losses import (
    compute_coreno_loss,
    compute_pgnn_loss,
    compute_probconserv_loss,
    compute_aphynity_loss,
)

__all__ = [
    "audit_gate_reliability", "calibrate_risk", "james_stein_gate", "bounded_simplex_grid", "DEFAULT_GATE", "add_gate_arguments", "gate_config",
    "RegularizedMahalanobisSupportGate",
    "SafeInvariantStaticEncoder",
    "CoReNO",
    "TCNBaseline",
    "MambaSSMBaseline",
    "DeepONetBaseline",
    "FNO1DBaseline",
    "PatchTSTBaseline",
    "PGNNPhysicsLossBaseline",
    "LocalizedFNOBaseline",
    "OperatorProbConservBaseline",
    "APHYNITYHybridBaseline",
    "make_model",
    "interp_1d_uniform",
    "trapezoidal_weights",
    "compute_coreno_loss",
    "compute_pgnn_loss",
    "compute_probconserv_loss",
    "compute_aphynity_loss",
]
