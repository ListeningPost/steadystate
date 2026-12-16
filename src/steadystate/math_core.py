"""Core arithmetic & fail-closed, metadata-verified safetensors loader for certified head patches.

Integrity model: read_patch() checks the certification flag, encoder id / digest, schema, shapes and (when present) a plain SHA-256 content digest. That is a safety contract and an accidental-corruption check, not cryptographic tamper resistance: nothing is signed.

Mirrors Listening Post's `decision-head-patch/1` contract so any solver/gate
improvement verified here backports directly to `worker-daemon/internal/backend/servescripts/head_patch_math.py`:

  dials_only:     softmax(s_base / T + b)
  option_linear:  softmax((s_base / T_base + delta_w @ h_norm + b) / T)

where `h_norm = h / max(||h||_2, 1e-6)` computed in float64 for bit-for-bit parity
across solver, readout, and serving.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

PATCH_FILE = "patch.safetensors"
SCHEMA = "decision-head-patch/1"
SCHEMA_2 = "decision-head-patch/2"  # adds hNorm "zscore_l2": the patch carries the reference mean and 1/spread of the encoder's output (tensors h_mu, h_inv_sd)
SCHEMAS = (SCHEMA, SCHEMA_2)
MODES = ("dials_only", "option_linear")
NORMS = ("l2", "zscore_l2")


class Refused(ValueError):
    """Raised when a patch fails certification gates or provenance checks."""


def sha256_canonical(obj: Any) -> str:
    """Deterministic SHA-256 over canonical UTF-8 JSON (preserves key order)."""
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8", "surrogatepass")
    return hashlib.sha256(raw).hexdigest()


def content_digest(manifest: dict[str, Any], tensors: dict[str, torch.Tensor]) -> str:
    """Non-keyed SHA-256 over the patch tensors (float32, name order), temperature(s), mode and the certification flag.

    Catches accidental corruption and casual edits of the numbers; it is NOT a signature (anyone who can edit the file can recompute it)."""
    h = hashlib.sha256()
    for name in sorted(tensors):
        h.update(name.encode("utf-8"))
        h.update(tensors[name].detach().to(dtype=torch.float32).contiguous().cpu().numpy().tobytes())
    scalars = {
        "mode": manifest.get("mode"),
        "temperature": float(manifest.get("temperature", 0.0)),
        "baseTemperature": float(manifest.get("baseTemperature", 0.0)),
        "passed": bool(manifest.get("certification", {}).get("passed")),
    }
    h.update(json.dumps(scalars, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def normalized(h: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """Row-wise L2 normalization in float64 with 1e-6 floor. With stats (mu, inv_sd) the rows are first centred and scaled: (h - mu) * inv_sd."""
    h64 = h.to(dtype=torch.float64)
    if stats is not None:
        h64 = (h64 - stats[0].to(dtype=torch.float64)) * stats[1].to(dtype=torch.float64)
    return h64 / h64.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def multi_layer_concat(layers: Sequence[np.ndarray]) -> np.ndarray:
    """L2-normalize each hidden layer [N, D] independently, then concatenate and rescale."""
    if not layers:
        raise ValueError("layers must be non-empty")
    normed = []
    for arr in layers:
        x = np.asarray(arr, dtype=np.float64)
        norms = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
        normed.append(x / norms)
    cat = np.concatenate(normed, axis=-1)
    return cat / np.sqrt(len(normed))


def patched_logits(
    manifest: dict[str, Any],
    s: torch.Tensor,
    h: torch.Tensor | None = None,
    delta_w: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    stats: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute float64 logits [N, C] matching Listening Post's head_patch_math.py."""
    s64 = s.to(dtype=torch.float64)
    mode = manifest["mode"]
    if bias is None:
        raise ValueError("bias tensor is required")
    b64 = bias.to(dtype=torch.float64)
    if mode == "dials_only":
        return s64 / float(manifest["temperature"]) + b64
    if mode == "option_linear":
        if h is None or delta_w is None:
            raise ValueError("h and delta_w tensors are required for option_linear mode")
        dw64 = delta_w.to(dtype=torch.float64)
        base_t = float(manifest["baseTemperature"])
        t = float(manifest["temperature"])
        return (s64 / base_t + normalized(h, stats) @ dw64.T + b64) / t
    raise ValueError(f"unknown head patch mode {mode!r}")


class Patch:
    """Loaded, certified head patch (manifest + small CPU tensors)."""

    def __init__(
        self,
        manifest: dict[str, Any],
        bias: torch.Tensor,
        delta_w: torch.Tensor | None,
        stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.manifest = manifest
        self.bias = bias
        self.delta_w = delta_w
        self.stats = stats  # (h_mu, h_inv_sd) of a zscore_l2 patch: h is then given RAW and standardized here

    def predict_proba(self, s_base: np.ndarray | torch.Tensor, h: np.ndarray | torch.Tensor | None = None) -> np.ndarray:
        s_t = torch.as_tensor(s_base, dtype=torch.float64)
        h_t = None if h is None else torch.as_tensor(h, dtype=torch.float64)
        logits = patched_logits(self.manifest, s_t, h_t, self.delta_w, self.bias, self.stats)
        probs = torch.softmax(logits, dim=-1)
        if not bool(torch.isfinite(probs).all()):
            raise RuntimeError("patched probabilities are not finite")
        return probs.detach().cpu().numpy()


def read_patch(
    path: str | Path,
    *,
    expected_encoder_id: str | None = None,
    expected_encoder_sha256: str | None = None,
    expected_hidden_size: int | None = None,
    expected_option_keys: Sequence[str] | None = None,
) -> Patch:
    """Fail-closed safetensors patch loader. Refuses any uncertified or mismatched artifact."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            manifest = json.loads(meta["manifest"])
            names = set(f.keys())
            tensors = {n: f.get_tensor(n) for n in ("bias", "delta_w", "h_mu", "h_inv_sd") if n in names}
        passed = manifest["certification"]["passed"]
        mode = manifest["mode"]
        keys = manifest["optionKeys"]
    except Exception as exc:
        raise Refused(f"invalid head patch artifact: {type(exc).__name__}: {exc}") from exc

    h_norm = manifest.get("hNorm", "l2")
    if manifest.get("schemaVersion") not in SCHEMAS or mode not in MODES or h_norm not in NORMS or (h_norm != "l2" and manifest.get("schemaVersion") != SCHEMA_2):
        raise Refused(f"unsupported head patch schema/mode ({manifest.get('schemaVersion')}, {mode})")
    if passed is not True:
        raise Refused("this head patch did not pass its certification gates: it is not used")
    if expected_encoder_id and manifest.get("baseModel", {}).get("id") != expected_encoder_id:
        raise Refused(
            f"encoder mismatch: patch fitted on {manifest.get('baseModel', {}).get('id')}, expected {expected_encoder_id}"
        )
    if expected_encoder_sha256 and manifest.get("baseDirSha256") != expected_encoder_sha256:
        raise Refused("encoder weight digest mismatch")
    if expected_hidden_size is not None and int(manifest.get("hiddenSize", -1)) != int(expected_hidden_size):
        raise Refused(f"hidden size mismatch: patch={manifest.get('hiddenSize')}, expected={expected_hidden_size}")
    if expected_option_keys is not None and list(keys) != list(expected_option_keys):
        raise Refused(f"optionKeys mismatch: patch={keys}, expected={list(expected_option_keys)}")
    if not isinstance(keys, list) or len(keys) < 2 or float(manifest.get("temperature", 0.0)) <= 0.0:
        raise Refused("invalid optionKeys or non-positive temperature")

    expected_shapes: dict[str, tuple[int, ...]] = {"bias": (len(keys),)}
    if mode == "option_linear":
        if float(manifest.get("baseTemperature", 0.0)) <= 0.0:
            raise Refused("option_linear patch missing positive baseTemperature")
        expected_shapes["delta_w"] = (len(keys), int(manifest["hiddenSize"]))

    zscored = h_norm == "zscore_l2" and mode == "option_linear"
    if zscored:
        expected_shapes["h_mu"] = expected_shapes["h_inv_sd"] = (int(manifest["hiddenSize"]),)

    for name, shape in expected_shapes.items():
        t = tensors.get(name)
        if t is None or tuple(t.shape) != shape or not bool(torch.isfinite(t).all()):
            raise Refused(f"tensor {name} missing, wrong shape (expected {shape}), or non-finite")

    if zscored and not bool((tensors["h_inv_sd"] > 0).all()):
        raise Refused("tensor h_inv_sd must be strictly positive (a zero or negative scale would flip or erase features)")
    digest = manifest.get("contentSha256")  # optional: files written before it was added carry none and still load
    if digest is not None and digest != content_digest(manifest, tensors):
        raise Refused("content digest mismatch: tensors or temperature differ from what was certified (corrupted or edited file)")
    stats = (tensors["h_mu"], tensors["h_inv_sd"]) if zscored else None
    return Patch(manifest, tensors["bias"], tensors.get("delta_w"), stats)
