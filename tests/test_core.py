"""Unit tests for SteadyState's core solver, fail-closed gate, safetensors loader, and online conformal control."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from steadystate import (
    AdaptiveConformalRiskController,
    CertificationPolicy,
    MondrianConformalRiskController,
    Refused,
    certify_patch,
    compute_anchor_stats,
    fit_anchored_patch,
    fit_global_head,
    read_patch,
    save_patch_safetensors,
)


def _synthetic_imbalanced_problem(seed: int = 42, n_ref: int = 300, n_fit: int = 160, n_check: int = 120, d: int = 16):
    """Binary rare-event problem with a mild domain shift between reference cohort and target subject."""
    rng = np.random.default_rng(seed)
    w_ref = np.zeros(d, dtype=np.float64)
    w_ref[0] = 2.0
    w_target = np.zeros(d, dtype=np.float64)
    w_target[0] = 1.0
    w_target[1] = 2.2

    def sample(n: int, w: np.ndarray, pos_rate: float) -> tuple[np.ndarray, np.ndarray]:
        y = (rng.random(n) < pos_rate).astype(np.int64)
        # Ensure minimum positive support for deterministic tests
        y[: max(6, int(n * pos_rate))] = 1
        rng.shuffle(y)
        h = rng.normal(0.0, 0.7, size=(n, d))
        h[y == 1] += w
        h[y == 0] -= 0.4 * w
        return h, y

    h_ref, y_ref = sample(n_ref, w_ref, pos_rate=0.12)
    h_fit, y_fit = sample(n_fit, w_target, pos_rate=0.12)
    h_chk, y_chk = sample(n_check, w_target, pos_rate=0.15)
    return h_ref, y_ref, h_fit, y_fit, h_chk, y_chk


def test_certify_gate_refuses_rare_class_regression_even_when_overall_accuracy_rises() -> None:
    # 90 majority (class 0), 10 rare critical (class 1)
    y = np.array([0] * 90 + [1] * 10, dtype=np.int64)

    # Base gets 80/90 majority and 9/10 critical right (89% accuracy)
    base_probs = np.zeros((100, 2), dtype=np.float64)
    base_probs[:80] = [0.9, 0.1]
    base_probs[80:90] = [0.3, 0.7]
    base_probs[90:99] = [0.2, 0.8]
    base_probs[99] = [0.8, 0.2]

    # Patch improves overall accuracy to 95% (90/90 majority) while collapsing critical recall 0.90 -> 0.50
    patch_probs = np.zeros((100, 2), dtype=np.float64)
    patch_probs[:90] = [0.95, 0.05]
    patch_probs[90:95] = [0.2, 0.8]
    patch_probs[95:100] = [0.8, 0.2]

    policy = CertificationPolicy(
        min_macro_f1_gain=0.0,
        max_general_class_recall_drop=0.03,
        max_critical_class_recall_drop=0.01,
        critical_classes=(1,),
        min_support_to_gate=3,
    )
    cert = certify_patch(base_probs, patch_probs, y, n_classes=2, option_keys=("background", "seizure"), policy=policy)
    assert cert.passed is False
    assert cert.delta_accuracy > 0.0
    assert any("critical class 'seizure'" in r for r in cert.reasons)


def test_solver_safetensors_roundtrip_and_fail_closed_loader(tmp_path: Path) -> None:
    h_ref, y_ref, h_fit, y_fit, h_chk, y_chk = _synthetic_imbalanced_problem()
    global_head = fit_global_head(h_ref, y_ref, n_classes=2)
    anchor = compute_anchor_stats(h_ref)

    s_fit = global_head.logits(h_fit)
    s_chk = global_head.logits(h_chk)
    patch = fit_anchored_patch(
        s_fit,
        h_fit,
        y_fit,
        n_classes=2,
        anchor=anchor,
        critical_classes=(1,),
        betas=(0.0, 0.5, 1.0),
        lambdas_l2=(1e-2, 1e-1),
        lambdas_anchor=(0.0, 0.1),
    )

    base_probs = global_head.predict_proba(h_chk)
    patch_probs = patch.predict_proba(s_chk, h_chk)
    assert np.all(np.isfinite(patch_probs))
    assert np.allclose(patch_probs.sum(axis=-1), 1.0, atol=1e-6)

    cert_pass = certify_patch(
        base_probs,
        patch_probs,
        y_chk,
        n_classes=2,
        option_keys=("background", "seizure"),
        policy=CertificationPolicy(min_macro_f1_gain=-1.0, max_general_class_recall_drop=1.0, max_critical_class_recall_drop=1.0),
    )
    assert cert_pass.passed is True

    good_path = tmp_path / "good_patch.safetensors"
    save_patch_safetensors(
        good_path,
        patch,
        cert_pass,
        encoder_id="test-encoder",
        encoder_sha256="a" * 64,
        option_keys=("background", "seizure"),
        subject_id="sub01",
        dataset="synthetic",
    )

    loaded = read_patch(
        good_path,
        expected_encoder_id="test-encoder",
        expected_encoder_sha256="a" * 64,
        expected_hidden_size=h_chk.shape[1],
        expected_option_keys=("background", "seizure"),
    )
    loaded_probs = loaded.predict_proba(s_chk, h_chk)
    assert np.allclose(loaded_probs, patch_probs, atol=1e-5)

    # Provenance and schema mismatches must all fail closed
    with pytest.raises(Refused, match="encoder mismatch"):
        read_patch(good_path, expected_encoder_id="other-encoder")
    with pytest.raises(Refused, match="digest mismatch"):
        read_patch(good_path, expected_encoder_sha256="b" * 64)
    with pytest.raises(Refused, match="hidden size mismatch"):
        read_patch(good_path, expected_hidden_size=h_chk.shape[1] + 1)
    with pytest.raises(Refused, match="optionKeys mismatch"):
        read_patch(good_path, expected_option_keys=("seizure", "background"))

    # An uncertified patch written to disk must be refused by read_patch()
    cert_fail = certify_patch(
        base_probs,
        patch_probs,
        y_chk,
        n_classes=2,
        option_keys=("background", "seizure"),
        policy=CertificationPolicy(min_macro_f1_gain=99.0),
    )
    assert cert_fail.passed is False
    bad_path = tmp_path / "rejected_patch.safetensors"
    save_patch_safetensors(
        bad_path,
        patch,
        cert_fail,
        encoder_id="test-encoder",
        encoder_sha256="a" * 64,
        option_keys=("background", "seizure"),
        subject_id="sub01",
        dataset="synthetic",
    )
    with pytest.raises(Refused, match="did not pass its certification gates"):
        read_patch(bad_path)

    # Corrupt / non-safetensors file must be refused
    corrupt_path = tmp_path / "corrupt.safetensors"
    corrupt_path.write_bytes(b"not a safetensors file")
    with pytest.raises(Refused, match="invalid head patch artifact"):
        read_patch(corrupt_path)


def test_online_aci_controls_miscoverage_under_drift_better_than_static() -> None:
    rng = np.random.default_rng(7)
    n_cal, n_stream = 150, 600

    # Calibration slice: clean well-calibrated predictions
    y_cal = rng.integers(0, 2, size=n_cal)
    p_cal = np.zeros((n_cal, 2), dtype=np.float64)
    conf_cal = rng.uniform(0.85, 0.99, size=n_cal)
    p_cal[np.arange(n_cal), y_cal] = conf_cal
    p_cal[np.arange(n_cal), 1 - y_cal] = 1.0 - conf_cal

    # Stream undergoes strong confidence miscalibration / drift
    y_stream = rng.integers(0, 2, size=n_stream)
    p_stream = np.zeros((n_stream, 2), dtype=np.float64)
    conf_stream = rng.uniform(0.55, 0.90, size=n_stream)
    flip = rng.random(n_stream) < 0.25
    pred = np.where(flip, 1 - y_stream, y_stream)
    p_stream[np.arange(n_stream), pred] = conf_stream
    p_stream[np.arange(n_stream), 1 - pred] = 1.0 - conf_stream

    online = AdaptiveConformalRiskController(alpha_target=0.05, gamma=0.02, window_size=150, frozen=False)
    online.calibrate(p_cal, y_cal)
    res_online = online.evaluate_stream(p_stream, y_stream)

    static = AdaptiveConformalRiskController(alpha_target=0.05, gamma=0.02, window_size=150, frozen=True)
    static.calibrate(p_cal, y_cal)
    res_static = static.evaluate_stream(p_stream, y_stream)

    assert abs(res_online.empirical_miscoverage - 0.05) < 0.03
    assert res_static.empirical_miscoverage > res_online.empirical_miscoverage + 0.05


def test_mondrian_warm_start_reduces_small_sample_abstention() -> None:
    rng = np.random.default_rng(11)
    # Only 3 rare-class (class 1) samples on the target patient's certify slice
    y_cal = np.array([0] * 80 + [1] * 3, dtype=np.int64)
    p_cal = np.zeros((83, 2), dtype=np.float64)
    p_cal[:80] = [0.95, 0.05]
    p_cal[80:] = [0.15, 0.85]

    y_stream = np.array([0] * 180 + [1] * 20, dtype=np.int64)
    rng.shuffle(y_stream)
    # Class-0 stream windows are slightly MORE confident than the calibration ones (0.96 vs 0.95), so they sit strictly inside the frozen class-0 threshold
    # rather than on it; a stream less confident than its calibration would be excluded from its own prediction set and abstain for a different reason.
    p_stream = np.where(y_stream[:, None] == 0, np.array([0.96, 0.04]), np.array([0.15, 0.85]))

    # Cold Mondrian has n=3 for class 1 -> ceil((3+1)*0.95)/3 > 1 -> threshold 1.0 -> high abstention
    cold = MondrianConformalRiskController(n_classes=2, alpha_target=0.05, gamma=0.01, frozen=True)
    cold.calibrate(p_cal, y_cal)
    res_cold = cold.evaluate_stream(p_stream, y_stream, critical_classes=(1,))

    # Warm-started Mondrian seeds class 1 from out-of-fold reference cohort scores
    warm = MondrianConformalRiskController(n_classes=2, alpha_target=0.05, gamma=0.01, frozen=True, class_alpha={1: 0.15})
    warm.warm_start(1, rng.uniform(0.05, 0.25, size=60))
    warm.calibrate(p_cal, y_cal)
    res_warm = warm.evaluate_stream(p_stream, y_stream, critical_classes=(1,))

    assert res_cold.abstention_rate > 0.80
    assert res_warm.abstention_rate < 0.20
    assert res_warm.critical_class_miscoverage is not None
    assert res_warm.critical_class_miscoverage <= 0.10


def _erased_critical_class_problem():
    """Certify slice with NO class-1 (critical) windows: the patch 'improves' macro-F1 on the remaining classes."""
    y = np.array([0] * 40 + [2] * 30, dtype=np.int64)  # class 1 is absent entirely
    base = np.zeros((70, 3))
    base[:, 0] = 0.6
    base[:, 1] = 0.2
    base[:, 2] = 0.2
    base[40:, 0], base[40:, 2] = 0.3, 0.5  # base gets class 2 right
    base[:20, 0], base[:20, 2] = 0.3, 0.5  # ... but misses half of class 0
    patch = base.copy()
    patch[:20, 0], patch[:20, 2] = 0.8, 0.1  # patch fixes those class-0 misses -> macro_f1 rises on observed classes
    patch[:, 1] = 0.1  # and never predicts the (absent) critical class
    patch = patch / patch.sum(axis=1, keepdims=True)
    return base, patch, y


def test_certify_refuses_critical_class_without_support_by_default() -> None:
    base, patch, y = _erased_critical_class_problem()
    keys = ("a", "crit", "c")
    permissive = CertificationPolicy(critical_classes=(1,), require_critical_support=False)
    old = certify_patch(base, patch, y, n_classes=3, option_keys=keys, policy=permissive)
    assert old.delta_macro_f1 > 0.0 and old.passed is True  # the old behaviour: the unsupported class is silently skipped

    default = CertificationPolicy(critical_classes=(1,))
    assert default.require_critical_support is True and default.require_all_class_support is False
    cert = certify_patch(base, patch, y, n_classes=3, option_keys=keys, policy=default)
    assert cert.passed is False
    assert any("critical class 'crit' lacks testable support in certify (n=0, need >= 3)" in r for r in cert.reasons)

    # under-supported but non-empty (n=2 < 3) is refused too
    y2 = y.copy()
    y2[:2] = 1
    cert2 = certify_patch(base, patch, y2, n_classes=3, option_keys=keys, policy=default)
    assert cert2.passed is False and any("n=2" in r for r in cert2.reasons)


def test_require_all_class_support_refuses_missing_non_critical_class() -> None:
    base, patch, y = _erased_critical_class_problem()
    keys = ("a", "crit", "c")
    # critical class (0) is well supported; class 1 (non-critical) is absent
    default = CertificationPolicy(critical_classes=(0,))
    assert certify_patch(base, patch, y, n_classes=3, option_keys=keys, policy=default).passed is True
    strict = CertificationPolicy(critical_classes=(0,), require_all_class_support=True)
    cert = certify_patch(base, patch, y, n_classes=3, option_keys=keys, policy=strict)
    assert cert.passed is False
    assert any("class 'crit' lacks testable support" in r for r in cert.reasons)


def test_content_digest_is_optional_and_detects_edits(tmp_path: Path) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file

    h_ref, y_ref, h_fit, y_fit, h_chk, y_chk = _synthetic_imbalanced_problem()
    gh = fit_global_head(h_ref, y_ref, n_classes=2)
    patch = fit_anchored_patch(gh.logits(h_fit), h_fit, y_fit, n_classes=2, anchor=compute_anchor_stats(h_ref), critical_classes=(1,), betas=(0.5,), lambdas_l2=(1e-1,), lambdas_anchor=(0.0,))
    cert = certify_patch(gh.predict_proba(h_chk), patch.predict_proba(gh.logits(h_chk), h_chk), y_chk, 2, ("background", "seizure"), CertificationPolicy(min_macro_f1_gain=-1.0, max_general_class_recall_drop=1.0, max_critical_class_recall_drop=1.0))
    path = tmp_path / "p.safetensors"
    manifest = save_patch_safetensors(path, patch, cert, encoder_id="e", encoder_sha256="a" * 64, option_keys=("background", "seizure"), subject_id="s", dataset="d")
    assert "contentSha256" in manifest and read_patch(path).manifest["contentSha256"] == manifest["contentSha256"]

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata())
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    # a file written before the digest existed (no contentSha256) still loads
    legacy = json.loads(meta["manifest"])
    del legacy["contentSha256"]
    old_path = tmp_path / "legacy.safetensors"
    save_file(tensors, str(old_path), metadata={"manifest": json.dumps(legacy)})
    assert read_patch(old_path).manifest["mode"] == manifest["mode"]
    # editing a tensor (or the temperature) without recomputing the digest is refused
    tensors["bias"] = tensors["bias"] + 1.0
    edited = tmp_path / "edited.safetensors"
    save_file(tensors, str(edited), metadata=meta)
    with pytest.raises(Refused, match="content digest mismatch"):
        read_patch(edited)
