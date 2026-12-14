"""SteadyState: fail-closed sub-second CPU adaptation & conformal risk control."""

from .conformal import AdaptiveConformalRiskController, ConformalStreamResult, MondrianConformalRiskController
from .gate import CertificationPolicy, CertificationResult, certify_patch, evaluate_metrics, save_patch_safetensors
from .math_core import MODES, SCHEMA, Patch, Refused, multi_layer_concat, normalized, patched_logits, read_patch
from .solver import (
    AnchorStats,
    FittedPatch,
    GlobalHead,
    compute_anchor_stats,
    fit_anchored_patch,
    fit_global_head,
    fit_naive_probe,
    fit_standalone_probe,
)

__all__ = [
    "AdaptiveConformalRiskController",
    "AnchorStats",
    "CertificationPolicy",
    "CertificationResult",
    "ConformalStreamResult",
    "FittedPatch",
    "GlobalHead",
    "MODES",
    "MondrianConformalRiskController",
    "Patch",
    "Refused",
    "SCHEMA",
    "certify_patch",
    "compute_anchor_stats",
    "evaluate_metrics",
    "fit_anchored_patch",
    "fit_global_head",
    "fit_naive_probe",
    "fit_standalone_probe",
    "multi_layer_concat",
    "normalized",
    "patched_logits",
    "read_patch",
    "save_patch_safetensors",
]
