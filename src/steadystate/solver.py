"""Seconds-scale CPU solvers for global heads, naive probes, and LP anchored class-balanced patches."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize


def _l2_normalize(h: np.ndarray) -> np.ndarray:
    h64 = np.asarray(h, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(h64, axis=-1, keepdims=True), 1e-6)
    return h64 / norms


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=-1, keepdims=True)


def _class_sample_weights(y: np.ndarray, n_classes: int, beta: float) -> np.ndarray:
    """Inverse-frequency class weights w_c = n_c ** (-beta), normalized to mean 1.0."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    class_w = np.where(counts > 0, np.power(np.maximum(counts, 1.0), -beta), 0.0)
    sw = class_w[y]
    mean_w = float(np.mean(sw))
    return sw / mean_w if mean_w > 0 else np.ones_like(sw)


@dataclass(frozen=True)
class AnchorStats:
    """Second-moment covariance C_anchor = (1/N) H_norm^T H_norm from the global reference cohort."""

    covariance: np.ndarray  # [D, D], float64
    n_rows: int


def compute_anchor_stats(h_ref: np.ndarray, shrinkage: float = 1e-3) -> AnchorStats:
    """Compute shrunk second-moment matrix C_anchor on L2-normalized reference representations."""
    hn = _l2_normalize(h_ref)
    n, d = hn.shape
    cov = (hn.T @ hn) / max(n, 1)
    if shrinkage > 0:
        cov = (1.0 - shrinkage) * cov + shrinkage * (np.trace(cov) / max(d, 1)) * np.eye(d, dtype=np.float64)
    return AnchorStats(covariance=cov, n_rows=n)


@dataclass(frozen=True)
class GlobalHead:
    """Frozen leave-one-subject-out global linear head producing baseline option logits s_base."""

    weight: np.ndarray  # [C, D]
    bias: np.ndarray  # [C]
    temperature: float
    n_classes: int

    def logits(self, h: np.ndarray) -> np.ndarray:
        hn = _l2_normalize(h)
        return (hn @ self.weight.T + self.bias) / self.temperature

    def predict_proba(self, h: np.ndarray) -> np.ndarray:
        return _softmax(self.logits(h))


def _fit_temperature(logits: np.ndarray, y: np.ndarray, sample_w: np.ndarray | None = None) -> float:
    """Fit scalar post-hoc temperature T > 0 by minimizing weighted NLL."""
    w = np.ones(len(y), dtype=np.float64) if sample_w is None else sample_w
    w = w / np.maximum(np.sum(w), 1e-12)

    def obj(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        scaled = logits / t
        scaled -= np.max(scaled, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(scaled), axis=-1))
        nll = lse - scaled[np.arange(len(y)), y]
        return float(np.sum(w * nll))

    res = minimize(obj, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -3.0, 3.0)))


def _solve_multinomial_lbfgs(
    h_norm: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    s_offset: np.ndarray | None = None,
    sample_w: np.ndarray | None = None,
    lambda_l2: float = 1.0,
    c_anchor: np.ndarray | None = None,
    lambda_anchor: float = 0.0,
    max_iter: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve convex regularized multinomial logistic regression in float64 with analytic gradient.

    Minimizes:
      sum_i w_i * CE(softmax(s_offset_i + W h_i + b), y_i)
      + 0.5 * lambda_l2 * ||W||_F^2
      + 0.5 * lambda_anchor * tr(W C_anchor W^T)
    """
    n, d = h_norm.shape
    c = n_classes
    w_i = np.ones(n, dtype=np.float64) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    w_norm = w_i / max(float(np.sum(w_i)), 1e-12)
    offset = np.zeros((n, c), dtype=np.float64) if s_offset is None else np.asarray(s_offset, dtype=np.float64)

    y_onehot = np.zeros((n, c), dtype=np.float64)
    y_onehot[np.arange(n), y] = 1.0

    # Effective quadratic penalty matrix M = lambda_l2 * I + lambda_anchor * C_anchor (scaled by 1/n-free convex form)
    reg_mat = lambda_l2 * np.eye(d, dtype=np.float64)
    if c_anchor is not None and lambda_anchor > 0.0:
        reg_mat = reg_mat + lambda_anchor * c_anchor

    x0 = np.zeros(c * d + c, dtype=np.float64)

    def fun_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        W = x[: c * d].reshape(c, d)
        b = x[c * d :]
        logits = offset + h_norm @ W.T + b
        z = logits - np.max(logits, axis=-1, keepdims=True)
        ez = np.exp(z)
        sum_ez = np.sum(ez, axis=-1, keepdims=True)
        probs = ez / sum_ez
        log_probs = z - np.log(sum_ez)

        ce = -np.sum(w_norm[:, None] * y_onehot * log_probs)
        wm = W @ reg_mat
        reg = 0.5 * float(np.sum(W * wm))
        loss = float(ce + reg)

        diff = (probs - y_onehot) * w_norm[:, None]  # [N, C]
        grad_W = diff.T @ h_norm + wm
        grad_b = np.sum(diff, axis=0)
        return loss, np.concatenate([grad_W.ravel(), grad_b])

    res = minimize(fun_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "ftol": 1e-10})
    W_opt = res.x[: c * d].reshape(c, d)
    b_opt = res.x[c * d :]
    return W_opt, b_opt


def fit_global_head(
    h_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    *,
    class_balance_beta: float = 0.5,
    lambda_l2: float = 1e-3,
    h_cal: np.ndarray | None = None,
    y_cal: np.ndarray | None = None,
) -> GlobalHead:
    """Fit frozen global linear head (M0) on training subjects."""
    hn = _l2_normalize(h_train)
    sw = _class_sample_weights(y_train, n_classes, beta=class_balance_beta)
    W, b = _solve_multinomial_lbfgs(hn, y_train, n_classes, sample_w=sw, lambda_l2=lambda_l2)
    temp = 1.0
    if h_cal is not None and y_cal is not None and len(y_cal) >= 20:
        cal_logits = _l2_normalize(h_cal) @ W.T + b
        temp = _fit_temperature(cal_logits, y_cal)
    return GlobalHead(weight=W, bias=b, temperature=temp, n_classes=n_classes)


@dataclass(frozen=True)
class FittedPatch:
    """Output of a single CPU head-patch fit."""

    mode: str  # "option_linear" | "dials_only"
    delta_w: np.ndarray  # [C, D]
    bias: np.ndarray  # [C]
    base_temperature: float
    temperature: float
    beta: float
    lambda_l2: float
    lambda_anchor: float
    fit_ms: float

    def predict_logits(self, s_base: np.ndarray, h: np.ndarray) -> np.ndarray:
        s64 = np.asarray(s_base, dtype=np.float64)
        hn = _l2_normalize(h)
        if self.mode == "dials_only":
            return s64 / self.temperature + self.bias
        return (s64 / self.base_temperature + hn @ self.delta_w.T + self.bias) / self.temperature

    def predict_proba(self, s_base: np.ndarray, h: np.ndarray) -> np.ndarray:
        return _softmax(self.predict_logits(s_base, h))


def fit_naive_probe(
    s_base_fit: np.ndarray,
    h_fit: np.ndarray,
    y_fit: np.ndarray,
    n_classes: int,
    *,
    lambda_l2: float = 1e-3,
) -> FittedPatch:
    """Baseline M1: an unweighted per-patient linear probe fitted as a RESIDUAL on the global head's logits (no C_anchor, no class balance): the same form as the anchored patch, so M1 against M2 isolates what the anchor and the class weights add."""
    t0 = time.perf_counter()
    hn = _l2_normalize(h_fit)
    dw, db = _solve_multinomial_lbfgs(
        hn, y_fit, n_classes, s_offset=np.asarray(s_base_fit, dtype=np.float64), sample_w=None, lambda_l2=lambda_l2
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FittedPatch(mode="option_linear", delta_w=dw, bias=db, base_temperature=1.0, temperature=1.0, beta=0.0, lambda_l2=lambda_l2, lambda_anchor=0.0, fit_ms=elapsed_ms)


def fit_standalone_probe(h_fit: np.ndarray, y_fit: np.ndarray, n_classes: int, *, lambda_l2: float = 1e-3) -> FittedPatch:
    """Baseline M1s: the probe the encoder benchmarks use: a plain unweighted ridge/logistic head on the patient's calibration data ALONE (no global head underneath). Expressed in the same container by an infinite base temperature, so the global logits drop out."""
    t0 = time.perf_counter()
    hn = _l2_normalize(h_fit)
    W, b = _solve_multinomial_lbfgs(hn, y_fit, n_classes, s_offset=np.zeros((len(y_fit), n_classes), dtype=np.float64), sample_w=None, lambda_l2=lambda_l2)
    return FittedPatch(mode="option_linear", delta_w=W, bias=b, base_temperature=float("inf"), temperature=1.0, beta=0.0, lambda_l2=lambda_l2, lambda_anchor=0.0, fit_ms=(time.perf_counter() - t0) * 1000.0)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, np.ndarray]:
    recalls = np.full(n_classes, np.nan, dtype=np.float64)
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        if tp + fn > 0:
            rec = tp / (tp + fn)
            recalls[c] = rec
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return (float(np.mean(f1s)) if f1s else 0.0), recalls


def fit_anchored_patch(
    s_base_fit: np.ndarray,
    h_fit: np.ndarray,
    y_fit: np.ndarray,
    n_classes: int,
    *,
    anchor: AnchorStats | None = None,
    s_base_val: np.ndarray | None = None,
    h_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    betas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    lambdas_l2: Sequence[float] = (1e-3, 1e-2, 1e-1),
    lambdas_anchor: Sequence[float] = (0.0, 0.05, 0.25, 1.0),
    critical_classes: Sequence[int] = (),
    base_temperature: float = 1.0,
) -> FittedPatch:
    """LP Method M2: CPU anchored, class-balanced decision-head patch with rare-class-safe hyperparameter selection."""
    t0 = time.perf_counter()
    hn_fit = _l2_normalize(h_fit)
    s_fit = np.asarray(s_base_fit, dtype=np.float64) / base_temperature
    c_anc = None if anchor is None else anchor.covariance
    anc_grid = (0.0,) if c_anc is None else lambdas_anchor

    # If no explicit validation split is passed, carve a chronological tail 25% of fit as internal CV check
    if s_base_val is None or h_val is None or y_val is None:
        split = max(1, int(0.75 * len(y_fit)))
        tr_idx = np.arange(0, split)
        va_idx = np.arange(split, len(y_fit))
        s_tr, h_tr, y_tr = s_fit[tr_idx], hn_fit[tr_idx], y_fit[tr_idx]
        s_va, h_va, y_va = s_fit[va_idx], hn_fit[va_idx], y_fit[va_idx]
    else:
        s_tr, h_tr, y_tr = s_fit, hn_fit, y_fit
        s_va = np.asarray(s_base_val, dtype=np.float64) / base_temperature
        h_va = _l2_normalize(h_val)
        y_va = y_val

    base_pred_va = np.argmax(s_va, axis=-1)
    _, base_rec_va = _macro_f1(y_va, base_pred_va, n_classes)

    best_score = -1e9
    best_cfg = (betas[0], lambdas_l2[0], anc_grid[0])

    for beta in betas:
        sw_tr = _class_sample_weights(y_tr, n_classes, beta=beta)
        for lam_l2 in lambdas_l2:
            for lam_anc in anc_grid:
                dw, db = _solve_multinomial_lbfgs(
                    h_tr,
                    y_tr,
                    n_classes,
                    s_offset=s_tr,
                    sample_w=sw_tr,
                    lambda_l2=lam_l2,
                    c_anchor=c_anc,
                    lambda_anchor=lam_anc,
                    max_iter=80,
                )
                logits_va = s_va + h_va @ dw.T + db
                pred_va = np.argmax(logits_va, axis=-1)
                mf1, rec = _macro_f1(y_va, pred_va, n_classes)

                # Penalize any candidate that regresses worst-class or critical-class recall relative to base
                penalty = 0.0
                for c in range(n_classes):
                    if np.isnan(base_rec_va[c]) or np.isnan(rec[c]):
                        continue
                    drop = base_rec_va[c] - rec[c]
                    if drop > 0:
                        weight = 4.0 if c in critical_classes else 1.0
                        penalty += weight * drop

                score = mf1 - penalty
                if score > best_score:
                    best_score = score
                    best_cfg = (beta, lam_l2, lam_anc)

    best_beta, best_l2, best_anc = best_cfg
    sw_full = _class_sample_weights(y_fit, n_classes, beta=best_beta)
    dw_final, db_final = _solve_multinomial_lbfgs(
        hn_fit,
        y_fit,
        n_classes,
        s_offset=s_fit,
        sample_w=sw_full,
        lambda_l2=best_l2,
        c_anchor=c_anc,
        lambda_anchor=best_anc,
        max_iter=120,
    )

    # Fit post-patch calibration temperature on validation logits if available
    temp = 1.0
    if len(y_va) >= 20:
        val_logits = s_va + h_va @ dw_final.T + db_final
        temp = _fit_temperature(val_logits, y_va)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FittedPatch(
        mode="option_linear",
        delta_w=dw_final,
        bias=db_final,
        base_temperature=base_temperature,
        temperature=temp,
        beta=best_beta,
        lambda_l2=best_l2,
        lambda_anchor=best_anc,
        fit_ms=elapsed_ms,
    )
