"""Fail-closed per-class non-regression gate & metadata-verified, provenance-pinned safetensors serialization (LP Method M3).

Integrity model: a patch file carries its certification manifest; read_patch() refuses uncertified patches and encoder-id / schema / digest / shape mismatches. This is a safety contract, not cryptographic tamper resistance: the file is not signed, so anyone who can edit it can also rewrite its manifest."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import save_file

from .math_core import SCHEMA, SCHEMA_2, content_digest, sha256_canonical
from .solver import FittedPatch


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    nll: float
    per_class_recall: list[float | None]
    per_class_support: list[int]


def evaluate_metrics(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> Metrics:
    """Compute overall + per-class recall and NLL."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    pred = np.argmax(p, axis=-1)
    acc = float(np.mean(pred == y))
    nll = float(-np.mean(np.log(p[np.arange(len(y)), y])))

    recalls: list[float | None] = []
    supports: list[int] = []
    valid_recs: list[float] = []
    f1s: list[float] = []
    for c in range(n_classes):
        sup = int(np.sum(y == c))
        supports.append(sup)
        if sup == 0:
            recalls.append(None)
            continue
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        rec = tp / sup
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recalls.append(float(rec))
        valid_recs.append(float(rec))
        f1s.append(float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

    return Metrics(
        accuracy=acc,
        balanced_accuracy=float(np.mean(valid_recs)) if valid_recs else 0.0,
        macro_f1=float(np.mean(f1s)) if f1s else 0.0,
        nll=nll,
        per_class_recall=recalls,
        per_class_support=supports,
    )


@dataclass(frozen=True)
class CertificationPolicy:
    """Fail-closed non-regression policy modeled after FDA PCCP + LP per-class gates."""

    min_macro_f1_gain: float = 0.0
    max_general_class_recall_drop: float = 0.03
    max_critical_class_recall_drop: float = 0.01
    critical_classes: tuple[int, ...] = ()
    min_support_to_gate: int = 3
    require_nll_non_regression: bool = False
    max_nll_increase: float = 0.05
    # Fail closed on missing evidence: a critical class with fewer than `min_support_to_gate` certify windows cannot be tested, so the patch is refused (False restores the old behaviour of skipping that class).
    require_critical_support: bool = True
    # Strict multi-class mode (e.g. sleep staging): refuse when ANY class 0..n_classes-1 lacks `min_support_to_gate` certify windows.
    require_all_class_support: bool = False


@dataclass(frozen=True)
class CertificationResult:
    passed: bool
    reasons: list[str]
    base_metrics: Metrics
    patch_metrics: Metrics
    delta_macro_f1: float
    delta_accuracy: float
    worst_class_recall_delta: float


def certify_patch(
    base_probs_check: np.ndarray,
    patch_probs_check: np.ndarray,
    y_check: np.ndarray,
    n_classes: int,
    option_keys: Sequence[str],
    policy: CertificationPolicy,
) -> CertificationResult:
    """Decide whether a fitted patch is certified for promotion (fail-closed)."""
    base_m = evaluate_metrics(base_probs_check, y_check, n_classes)
    patch_m = evaluate_metrics(patch_probs_check, y_check, n_classes)
    reasons: list[str] = []

    d_mf1 = patch_m.macro_f1 - base_m.macro_f1
    d_acc = patch_m.accuracy - base_m.accuracy

    if d_mf1 < policy.min_macro_f1_gain:
        reasons.append(f"macro_f1 delta {d_mf1:+.4f} below minimum {policy.min_macro_f1_gain:+.4f}")

    if policy.require_nll_non_regression and (patch_m.nll - base_m.nll) > policy.max_nll_increase:
        reasons.append(f"nll degraded by {patch_m.nll - base_m.nll:+.4f} (limit {policy.max_nll_increase:+.4f})")

    worst_delta = 0.0
    for c in range(n_classes):
        sup = base_m.per_class_support[c]
        b_rec = base_m.per_class_recall[c]
        p_rec = patch_m.per_class_recall[c]
        if sup < policy.min_support_to_gate or b_rec is None or p_rec is None:
            is_critical = c in policy.critical_classes
            if (is_critical and policy.require_critical_support) or policy.require_all_class_support:
                label = option_keys[c] if c < len(option_keys) else str(c)
                tag = "critical class" if is_critical else "class"
                reasons.append(f"{tag} '{label}' lacks testable support in certify (n={sup}, need >= {policy.min_support_to_gate})")
            continue
        delta = p_rec - b_rec
        worst_delta = min(worst_delta, delta)
        limit = (
            policy.max_critical_class_recall_drop
            if c in policy.critical_classes
            else policy.max_general_class_recall_drop
        )
        if delta < -limit:
            label = option_keys[c] if c < len(option_keys) else str(c)
            tag = "critical class" if c in policy.critical_classes else "class"
            reasons.append(
                f"{tag} '{label}' recall regressed {b_rec:.3f} -> {p_rec:.3f} (delta {delta:+.3f}, limit -{limit:.3f}, n={sup})"
            )

    return CertificationResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        base_metrics=base_m,
        patch_metrics=patch_m,
        delta_macro_f1=d_mf1,
        delta_accuracy=d_acc,
        worst_class_recall_delta=worst_delta,
    )


def save_patch_safetensors(
    out_path: str | Path,
    patch: FittedPatch,
    cert: CertificationResult,
    *,
    encoder_id: str,
    encoder_sha256: str,
    option_keys: Sequence[str],
    subject_id: str,
    dataset: str,
    conformal_meta: dict[str, Any] | None = None,
    h_stats: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Serialize patch weights + full fail-closed certification manifest to safetensors.

    h_stats=(mu, inv_sd): the reference statistics the encoder's output was standardized with before the patch was fitted. They are stored in the file (hNorm "zscore_l2", schema decision-head-patch/2), and
    read_patch() then standardizes RAW h the same way, so a loaded patch needs no outside state. Without it the patch expects h exactly as it was fitted (hNorm "l2")."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hidden_size = int(patch.delta_w.shape[1])

    manifest: dict[str, Any] = {
        "schemaVersion": SCHEMA if h_stats is None else SCHEMA_2,
        "mode": patch.mode,
        "hNorm": "l2" if h_stats is None else "zscore_l2",
        "baseModel": {"id": encoder_id},
        "baseDirSha256": encoder_sha256,
        "hiddenSize": hidden_size,
        "dtype": "float32",
        "scorerVersion": "steadystate/1",
        "optionKeys": list(option_keys),
        "questionSchemaSha256": sha256_canonical({"dataset": dataset, "optionKeys": list(option_keys)}),
        "baseTemperature": float(patch.base_temperature),
        "temperature": float(patch.temperature),
        "solver": {
            "beta": float(patch.beta),
            "lambdaL2": float(patch.lambda_l2),
            "lambdaAnchor": float(patch.lambda_anchor),
            "fitMs": round(float(patch.fit_ms), 3),
        },
        "subjectId": subject_id,
        "dataset": dataset,
        "certification": {
            "passed": bool(cert.passed),
            "reasons": list(cert.reasons),
            "deltaMacroF1": round(float(cert.delta_macro_f1), 6),
            "deltaAccuracy": round(float(cert.delta_accuracy), 6),
            "worstClassRecallDelta": round(float(cert.worst_class_recall_delta), 6),
            "baseMetrics": asdict(cert.base_metrics),
            "patchMetrics": asdict(cert.patch_metrics),
        },
    }
    if conformal_meta is not None:
        manifest["conformal"] = conformal_meta

    tensors = {
        "bias": torch.tensor(patch.bias, dtype=torch.float32),
        "delta_w": torch.tensor(patch.delta_w, dtype=torch.float32),
    }
    if h_stats is not None and patch.mode == "option_linear":
        mu, inv_sd = (np.asarray(x, dtype=np.float64) for x in h_stats)
        if mu.shape != (hidden_size,) or inv_sd.shape != (hidden_size,) or not (np.isfinite(mu).all() and np.isfinite(inv_sd).all()):
            raise ValueError(f"h_stats must be two finite vectors of length {hidden_size}")
        tensors["h_mu"] = torch.tensor(mu, dtype=torch.float32)
        tensors["h_inv_sd"] = torch.tensor(inv_sd, dtype=torch.float32)
    manifest["contentSha256"] = content_digest(manifest, tensors)  # non-keyed integrity check, not a signature
    save_file(tensors, str(out_p), metadata={"manifest": json.dumps(manifest, separators=(",", ":"))})
    return manifest
