#!/usr/bin/env python3
"""METHOD 1, PU-Anchor: a causal, one-sided squared-hinge penalty from the target patient's OWN unlabeled low-M0 background windows (PLAN-steadystate-method-sprint-and-helpers.md, Method 1).
PRE-REGISTERED before any PU-Anchor score existed (this header was written first and is not edited afterwards).

Objective. The exact `solver._solve_multinomial_lbfgs` objective (class-balanced CE with offset s_base, lambda_l2, lambda_anchor * tr(W C_anchor W^T)) plus
    R_PU(dW, b) = gamma / (2 |U|) * sum_{u in U} max(0, (dW_1 - dW_0)^T h_u + (b_1 - b_0))^2          (convex, one-sided: it only forbids raising the seizure logit on the patient's own background)
with h_u the L2-normalised, reference-(mu, sd)-standardised windows of U. Analytic gradient (checked against central finite differences, max error < 1e-6, before any scoring; the script aborts otherwise):
r_u = (dW_1 - dW_0)^T h_u + (b_1 - b_0), g_u = gamma/|U| * max(0, r_u); grad dW_1 += sum_u g_u h_u, grad dW_0 -= the same, grad b_1 += sum g_u, grad b_0 -= sum g_u. The selection rule over the grid is the library's
(`fit_anchored_patch`: macro-F1 on `select` minus 4x the critical-class recall drop vs M0, strictly-greater wins); gamma is the OUTERMOST loop, so gamma = 0 is evaluated first and wins every tie (gamma = 0 reproduces M3 exactly; checked).

Arms (CBraMod, LaBraM, universal-brain on CHB-MIT; Siena CBraMod; Helsinki CBraMod and LaBraM; each through the unchanged 06a LOSO reference, M0, split, and fail-closed gate on `certify`):
  M3          the locked baseline (single-window features, 06a pipeline; reproduced to 0.0 difference by scripts/22_helper1_parity.py)
  PU-Static   U = the patient's own `fit`-slice windows whose M0 seizure probability is strictly below that window set's 95th percentile (q_bg = 0.95, fixed; labels are never used to build U).
              Grid: gamma in {0, 0.5, 2, 8, 32} x the library's (beta, lambda_l2, lambda_anchor) grid, all chosen on `select`; certified on `certify` by the unchanged gate (fail -> M0).
  PU-Online   strictly causal, zero labels: starting from the certified PU-Static patch (M0 if the gate refused), every 30 min of elapsed `test` stream (blocks start at the first test window) take every window of the
              patient's timeline with ts in [t_block - 4 h, t_block) (strictly past; the current block and the future are never read) whose M0 probability is below the 95th percentile of that buffer, re-solve the same
              objective against the original `fit` labeled rows with the `select`-chosen (beta, lambda_l2, lambda_anchor, gamma) and the static patch's temperature, and score the block. Buffers with < 30 windows use the static patch.
  +B4         each arm also through the B4 watchdog (K = 2, fallback M0 at tau 0.5 for 60 min).
  Exploratory (descriptive only, never part of the bar, fixed before scoring): PU-Static with gamma forced to 2 / 8 / 32 for every patient (hyperparameters otherwise chosen on `select`).

Statistics (all at the locked semantics of 13/16: valid FROC = predicted-positive fraction <= 5% on 89 thresholds, 60 s re-paged alarms, paired subject bootstrap 10,000 resamples seed 20261214, percentile 95% CI, every row
reports the conditional-drop count). Also tau = 0.5 mean FA/h, event sensitivity, worst-patient FA/h, per-patient numbers for chb24, chb09, chb06, chb04 and PN10.

PASS BAR (Method 1). On CHB-MIT, a PU variant (PU-Static or PU-Online, no B4; either variant may be the one that counts, the same variant on all counted encoders) beats the locked single-window M3 on AT LEAST 2 OF THE 3 ENCODERS by
  (a) valid-FROC sensitivity at <= 0.25 or at <= 0.50 FA/h: difference >= +0.05 with the paired 95% CI lower bound > 0, OR
  (b) tau = 0.5 mean FA/h reduced by >= 30% of the baseline mean (point estimate) with the paired CI of the FA/h difference strictly < 0, AND the M3 event-sensitivity change at tau 0.5 having a paired CI lower bound >= -0.05.
Siena and Helsinki are reported without a bar. If the bar is not met the method FAILS; no rescue, no new arms after the test numbers.
usage: python scripts/22a_pu_anchor.py [--cohorts cb lb ub siena hel_cb hel_lb] [--selfcheck-only]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import _eval_common as E  # noqa: E402
from steadystate import compute_anchor_stats, fit_anchored_patch  # noqa: E402
from steadystate.solver import FittedPatch, _class_sample_weights, _fit_temperature, _l2_normalize, _macro_f1, _softmax, _solve_multinomial_lbfgs  # noqa: E402

DATA = Path.home() / "steadystate-data"
OUT = Path(__file__).resolve().parents[1] / "results/sprint"
Q_BG = 0.95
GAMMAS = (0.0, 0.5, 2.0, 8.0, 32.0)
EXPLORE_GAMMAS = (2.0, 8.0, 32.0)
BLOCK_SEC, ROLL_SEC, MIN_U = 1800.0, 4 * 3600.0, 30
NAMED = ("chb24", "chb09", "chb06", "chb04", "PN10")
COHORTS = {  # key -> (label, dir, kind)
    "cb": ("CHB-MIT CBraMod", DATA / "embeddings/cbramod/chb-mit", "chb"),
    "lb": ("CHB-MIT LaBraM", DATA / "combined/labram/chb-mit", "chb"),
    "ub": ("CHB-MIT universal-brain", DATA / "combined/universal-brain/chb-mit", "chb"),
    "siena": ("Siena CBraMod", DATA / "siena/emb/pre", "siena"),
    "hel_cb": ("Helsinki CBraMod", DATA / "helsinki/emb/pre", "hel"),
    "hel_lb": ("Helsinki LaBraM", DATA / "helsinki/emb/lb", "hel"),
}
SAVED_M3 = {"siena": DATA / "siena/m3_pre/single", "hel_cb": DATA / "helsinki/m3/pre/single", "hel_lb": DATA / "helsinki/m3/lb/single"}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# the solver with the PU penalty (a copy of solver._solve_multinomial_lbfgs plus R_PU; gamma = 0 takes the identical code path)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def objective_and_grad(x, h, onehot, w_norm, offset, reg_mat, U, gamma, c):
    n, d = h.shape
    W = x[: c * d].reshape(c, d); b = x[c * d :]
    logits = offset + h @ W.T + b
    z = logits - np.max(logits, axis=-1, keepdims=True); ez = np.exp(z); sum_ez = np.sum(ez, axis=-1, keepdims=True); probs = ez / sum_ez; log_probs = z - np.log(sum_ez)
    ce = -np.sum(w_norm[:, None] * onehot * log_probs); wm = W @ reg_mat
    loss = float(ce + 0.5 * float(np.sum(W * wm)))
    diff = (probs - onehot) * w_norm[:, None]
    grad_W = diff.T @ h + wm; grad_b = np.sum(diff, axis=0)
    if gamma > 0.0 and U is not None and len(U) > 0:
        r = U @ (W[1] - W[0]) + (b[1] - b[0])
        pos = np.maximum(r, 0.0)
        loss += float(gamma / (2.0 * len(U)) * np.sum(pos ** 2))
        g = gamma / len(U) * pos
        gw = U.T @ g
        grad_W[1] += gw; grad_W[0] -= gw; grad_b[1] += g.sum(); grad_b[0] -= g.sum()
    return loss, np.concatenate([grad_W.ravel(), grad_b])


def solve_pu(h_norm, y, *, offset, sample_w, lambda_l2, c_anchor, lambda_anchor, U, gamma, max_iter=120, x0=None, c=2):
    n, d = h_norm.shape
    w_norm = sample_w / max(float(np.sum(sample_w)), 1e-12)
    onehot = np.zeros((n, c)); onehot[np.arange(n), y] = 1.0
    reg_mat = lambda_l2 * np.eye(d)
    if c_anchor is not None and lambda_anchor > 0.0:
        reg_mat = reg_mat + lambda_anchor * c_anchor
    x_init = np.zeros(c * d + c) if x0 is None else x0
    res = minimize(objective_and_grad, x_init, args=(h_norm, onehot, w_norm, offset, reg_mat, U, gamma, c), jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "ftol": 1e-10})
    return res.x[: c * d].reshape(c, d), res.x[c * d :], res.x


def fit_pu_patch(s_fit, h_fit, y_fit, *, anchor, s_val, h_val, y_val, U, gammas=GAMMAS, betas=(0.0, 0.25, 0.5, 0.75, 1.0), lambdas_l2=(1e-3, 1e-2, 1e-1), lambdas_anchor=(0.0, 0.05, 0.25, 1.0), critical=(1,)):
    """fit_anchored_patch's selection loop with gamma as the outermost loop. Returns (FittedPatch, chosen gamma, solution vector)."""
    hn_fit = _l2_normalize(h_fit); s_fit = np.asarray(s_fit, np.float64); c_anc = anchor.covariance
    s_tr, h_tr, y_tr = s_fit, hn_fit, y_fit
    s_va = np.asarray(s_val, np.float64); h_va = _l2_normalize(h_val)
    base_pred = np.argmax(s_va, axis=-1); _, base_rec = _macro_f1(y_val, base_pred, 2)
    best_score, best_cfg = -1e9, (betas[0], lambdas_l2[0], lambdas_anchor[0], gammas[0])
    for gamma in gammas:
        for beta in betas:
            sw = _class_sample_weights(y_tr, 2, beta=beta)
            for lam_l2 in lambdas_l2:
                for lam_anc in lambdas_anchor:
                    dw, db, _ = solve_pu(h_tr, y_tr, offset=s_tr, sample_w=sw, lambda_l2=lam_l2, c_anchor=c_anc, lambda_anchor=lam_anc, U=U, gamma=gamma, max_iter=80)
                    pred = np.argmax(s_va + h_va @ dw.T + db, axis=-1); mf1, rec = _macro_f1(y_val, pred, 2)
                    penalty = 0.0
                    for k in range(2):
                        if np.isnan(base_rec[k]) or np.isnan(rec[k]):
                            continue
                        drop = base_rec[k] - rec[k]
                        if drop > 0:
                            penalty += (4.0 if k in critical else 1.0) * drop
                    if mf1 - penalty > best_score:
                        best_score, best_cfg = mf1 - penalty, (beta, lam_l2, lam_anc, gamma)
    beta, lam_l2, lam_anc, gamma = best_cfg
    sw_full = _class_sample_weights(y_fit, 2, beta=beta)
    dw, db, x = solve_pu(hn_fit, y_fit, offset=s_fit, sample_w=sw_full, lambda_l2=lam_l2, c_anchor=c_anc, lambda_anchor=lam_anc, U=U, gamma=gamma, max_iter=120)
    temp = _fit_temperature(s_va + h_va @ dw.T + db, y_val) if len(y_val) >= 20 else 1.0
    patch = FittedPatch(mode="option_linear", delta_w=dw, bias=db, base_temperature=1.0, temperature=temp, beta=beta, lambda_l2=lam_l2, lambda_anchor=lam_anc, fit_ms=0.0)
    return patch, gamma, x


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# self-checks (run before any score)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def selfcheck() -> dict:
    rng = np.random.default_rng(0); n, d, c, m = 80, 9, 2, 40
    h = _l2_normalize(rng.normal(size=(n, d))); y = (rng.random(n) < 0.3).astype(int); U = _l2_normalize(rng.normal(size=(m, d)) + 0.5)
    sw = _class_sample_weights(y, c, 0.5); w_norm = sw / sw.sum(); onehot = np.eye(c)[y]; off = rng.normal(size=(n, c)); reg = 0.05 * np.eye(d)
    max_err, active = 0.0, []
    for scale in (0.5, 0.05):  # a point where the hinge is active on every u, and one where it is active on some u and inactive on others
        x = rng.normal(size=c * d + c) * scale; (x.__setitem__(c * d + 1, x[c * d + 1] - np.median(U @ (x[d : 2 * d] - x[:d]) + x[c * d + 1] - x[c * d])) if scale < 0.5 else None); args = (h, onehot, w_norm, off, reg, U, 3.0, c)
        _, g = objective_and_grad(x, *args); fd = np.zeros_like(x); eps = 1e-6
        for k in range(len(x)):
            e = np.zeros_like(x); e[k] = eps
            fd[k] = (objective_and_grad(x + e, *args)[0] - objective_and_grad(x - e, *args)[0]) / (2 * eps)
        max_err = max(max_err, float(np.abs(g - fd).max())); active.append(float(np.mean((U @ (x[d : 2 * d] - x[:d]) + x[c * d + 1] - x[c * d]) > 0)))
    # gamma = 0 reproduces the library solver bit for bit
    dw0, db0, _ = solve_pu(h, y, offset=off, sample_w=sw, lambda_l2=0.05, c_anchor=None, lambda_anchor=0.0, U=U, gamma=0.0, max_iter=120)
    dw1, db1 = _solve_multinomial_lbfgs(h, y, c, s_offset=off, sample_w=sw, lambda_l2=0.05, max_iter=120)
    same = bool(np.array_equal(dw0, dw1) and np.array_equal(db0, db1))
    # the penalty does what it says: the hinge value on U drops as gamma grows
    pen = []
    for gm in (0.0, 8.0, 64.0):
        dw, db, _ = solve_pu(h, y, offset=off, sample_w=sw, lambda_l2=0.05, c_anchor=None, lambda_anchor=0.0, U=U, gamma=gm, max_iter=200)
        pen.append(float(np.mean(np.maximum(U @ (dw[1] - dw[0]) + db[1] - db[0], 0.0) ** 2)))
    res = {"max_grad_error": max_err, "gamma0_bit_identical_to_library": same, "mean_hinge_sq_on_U_at_gamma_0_8_64": pen, "hinge_active_fraction_at_the_two_test_points": active}
    print("[selfcheck]", json.dumps(res), flush=True)
    if not (max_err < 1e-6 and same and pen[0] > pen[1] > pen[2]):
        raise SystemExit("SELF-CHECK FAILED")
    return res


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# per patient scoring
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def patch_prob(patch: FittedPatch, s_base: np.ndarray, hn: np.ndarray) -> np.ndarray:
    return _softmax((s_base / patch.base_temperature + hn @ patch.delta_w.T + patch.bias) / patch.temperature)[:, 1]


def pu_static(ctx, Z, y, sp, base, gamma_force=None):
    """returns (certified probabilities on select/test, chosen gamma, gate, patch, |U|)"""
    g = ctx.glob
    p0_fit = g.predict_proba(Z[sp.fit])[:, 1]
    keep = p0_fit < np.quantile(p0_fit, Q_BG)
    U = _l2_normalize(Z[sp.fit][keep]) if keep.any() else None
    gammas = GAMMAS if gamma_force is None else (float(gamma_force),)
    patch, gamma, x = fit_pu_patch(base["s"]["fit"], Z[sp.fit], y[sp.fit], anchor=ctx.anchor, s_val=base["s"]["sel"], h_val=Z[sp.select], y_val=y[sp.select], U=U, gammas=gammas)
    from steadystate import certify_patch
    p0 = {"sel": g.predict_proba(Z[sp.select]), "cer": g.predict_proba(Z[sp.certify]), "tst": g.predict_proba(Z[sp.test])}
    p2 = {"sel": patch_prob(patch, base["s"]["sel"], _l2_normalize(Z[sp.select])), "cer": patch_prob(patch, base["s"]["cer"], _l2_normalize(Z[sp.certify])), "tst": patch_prob(patch, base["s"]["tst"], _l2_normalize(Z[sp.test]))}
    cert = certify_patch(p0["cer"], np.stack([1 - p2["cer"], p2["cer"]], 1), y[sp.certify], 2, E.OPTION_KEYS, E.POLICY)
    out = {sl: (p2[sl] if cert.passed else p0[sl][:, 1]).astype(np.float32) for sl in ("sel", "tst")}
    return out, gamma, int(cert.passed), patch, (0 if U is None else len(U)), x


def pu_online(ctx, p, Z, y, sp, base, patch, gamma, gate, x_static):
    """strictly causal rolling re-solve every 30 min of test stream; windows are only read at ts < the block start"""
    p0_all = ctx.glob.predict_proba(Z)[:, 1]
    tst = sp.test; ts_all = p["ts"]; ts_t = ts_all[tst]
    if not gate or gamma == 0.0:
        return (base["m0_tst"] if not gate else patch_prob(patch, base["s"]["tst"], _l2_normalize(Z[tst]))).astype(np.float32), {"blocks": 0, "static_blocks": 0}
    hn_all = _l2_normalize(Z); hn_fit = hn_all[sp.fit]; s_fit = base["s"]["fit"]; y_fit = y[sp.fit]
    sw = _class_sample_weights(y_fit, 2, beta=patch.beta)
    hn_t = hn_all[tst]; s_t = base["s"]["tst"]
    t0 = ts_t[0]; blk = np.floor((ts_t - t0) / BLOCK_SEC).astype(int); out = np.zeros(len(tst), np.float32); x = x_static; nb = ns = 0
    for b in np.unique(blk):
        ix = np.where(blk == b)[0]; tb = t0 + b * BLOCK_SEC
        cand = np.where((ts_all >= tb - ROLL_SEC) & (ts_all < tb))[0]          # strictly past
        used = False
        if len(cand) >= MIN_U:
            keep = cand[p0_all[cand] < np.quantile(p0_all[cand], Q_BG)]
            if len(keep) >= MIN_U:
                dw, db, x = solve_pu(hn_fit, y_fit, offset=s_fit, sample_w=sw, lambda_l2=patch.lambda_l2, c_anchor=ctx.anchor.covariance, lambda_anchor=patch.lambda_anchor, U=hn_all[keep], gamma=gamma, max_iter=120, x0=x)
                pb = replace(patch, delta_w=dw, bias=db); used = True
        if not used:
            pb = patch; ns += 1
        nb += 1
        out[ix] = patch_prob(pb, s_t[ix], hn_t[ix])
    return out, {"blocks": nb, "static_blocks": ns}


def run_cohort(key: str) -> dict:
    label, path, kind = COHORTS[key]
    shards = E.load_cohort_shards(path)
    P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "window_sec": s["window_sec"], "X": s["h_last"]} for s in shards]
    cache = OUT / "cache" / key
    res = {"label": label, "dir": str(E.find_shard_dir(path)), "n_shards": len(P), "window_sec": shards[0]["window_sec"], "patients": {}, "skipped": {}}
    for i, p in enumerate(P):
        sp = E.patient_split(p)
        if sp is None:
            res["skipped"][p["id"]] = E.skip_reason(p); continue
        t1 = time.time(); ctx = E.build_loso_ctx(P, i, cache=cache); base = E.fit_m3(ctx, p["X"], p["y"], sp); Z = base["Z"]; y = p["y"]
        st, gamma, gate, patch, nU, xs = pu_static(ctx, Z, y, sp, base)
        on, info = pu_online(ctx, p, Z, y, sp, base, patch, gamma, gate, xs)
        ex = {}
        for gm in EXPLORE_GAMMAS:
            e_out, _, e_gate, _, _, _ = pu_static(ctx, Z, y, sp, base, gamma_force=gm); ex[f"E-gamma{gm:g}"] = e_out["tst"]
        r = {"stream": E.slice_streams(p, sp, "tst"), "m0": base["m0_tst"], "m3": base["m3_tst"], "static": st["tst"], "online": on, "gamma": gamma, "gate_m3": base["gate"], "gate_pu": gate, "nU": nU, "online_info": info, "explore": ex, "n_test": int(len(sp.test)), "static_vs_m3_max_diff": float(np.abs(st["tst"] - base["m3_tst"]).max()) if gamma == 0.0 else None}
        if key in SAVED_M3 and (SAVED_M3[key] / f"{p['id']}.npz").exists():
            sv = np.load(SAVED_M3[key] / f"{p['id']}.npz"); r["max_diff_vs_saved_m3"] = float(np.abs(base["m3_tst"] - sv["single_m3_tst"]).max())
        res["patients"][p["id"]] = r
        print(f"[{key}] {p['id']}: gate M3 {base['gate']} PU {gate}  gamma {gamma:g}  |U| {nU}  online blocks {info['blocks']} (static {info['static_blocks']})  gamma-0 gate same: {gate == base['gate']}" + (f"  max|M3-saved| {r['max_diff_vs_saved_m3']:.1e}" if "max_diff_vs_saved_m3" in r else "") + f"  ({time.time() - t1:.0f}s)", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# evaluation and report
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def evaluate(key: str, res: dict, bar: bool) -> tuple[list[str], dict]:
    ids = list(res["patients"]); R = [res["patients"][i] for i in ids]; S = [r["stream"] for r in R]
    arms_scores = {"M3 (locked baseline)": [r["m3"] for r in R], "PU-Static": [r["static"] for r in R], "PU-Online": [r["online"] for r in R]}
    fb = [r["m0"] for r in R]
    C = {n: E.froc_curves(S, sc) for n, sc in arms_scores.items()}
    CB = {n + " + B4": E.froc_curves(S, sc, fb_scores=fb, k=2) for n, sc in arms_scores.items()}
    CE = {f"[exploratory] PU-Static gamma={g}": E.froc_curves(S, [r["explore"][f"E-gamma{g}"] for r in R]) for g in ("2", "8", "32")}
    W = E.boot_weights(len(ids)); n = len(ids)
    md = [f"### {res['label']} (n = {n}: {', '.join(ids)}; shard folder `{res['dir']}`, {res['n_shards']} shards, window {res['window_sec']:g} s; skipped {len(res['skipped'])})", ""]
    md += ["Valid-FROC sensitivity, mean FA/h budget (difference vs the locked M3 [paired 95% CI]; drop = bootstrap draws with no feasible point):", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
    md += E.froc_rows(C, "M3 (locked baseline)", E.BUDGETS)[:]
    md += E.froc_rows({"M3 + B4": CB["M3 (locked baseline) + B4"], "PU-Static + B4": CB["PU-Static + B4"], "PU-Online + B4": CB["PU-Online + B4"]}, "M3 + B4", E.BUDGETS)
    md += E.froc_rows({"M3 (locked baseline)": C["M3 (locked baseline)"], **CE}, "M3 (locked baseline)", E.BUDGETS)[1:]
    md += ["", "Operating point tau = 0.5 (mean over patients; difference vs M3, paired 95% CI):", "", "| arm | event sensitivity | FA/h mean | FA/h worst (patient) | sens diff | FA/h diff | FA/h reduction (positive = fewer false alarms) |", "|---|---|---|---|---|---|---|"]
    bar_rows = {}
    for nm, c in {**C, **CB}.items():
        base = C["M3 (locked baseline)"] if "B4" not in nm else CB["M3 (locked baseline) + B4"]
        s, f = c["sens"][:, E.J5], c["fa"][:, E.J5]; bs, bf = base["sens"][:, E.J5], base["fa"][:, E.J5]
        worst = ids[int(np.argmax(f))]
        if nm in ("M3 (locked baseline)", "M3 (locked baseline) + B4"):
            md.append(f"| {nm} | {np.nanmean(s):.3f} | {f.mean():.3f} | {f.max():.2f} ({worst}) | | | |"); continue
        ds = E.paired_subject_bootstrap(s, bs); df = E.paired_subject_bootstrap(f, bf)
        rel = -(f.mean() - bf.mean()) / max(bf.mean(), 1e-9)
        md.append(f"| {nm} | {np.nanmean(s):.3f} | {f.mean():.3f} | {f.max():.2f} ({worst}) | {E.fmt_ci(ds[:3])} | {E.fmt_ci(df[:3])} | {100 * rel:+.1f}% |")
        if "B4" not in nm:
            r25, r50 = E.paired_froc_ci(c, base, 0.25, W), E.paired_froc_ci(c, base, 0.50, W)
            a_ok = (r25["diff"] >= 0.05 and r25["lo"] > 0) or (r50["diff"] >= 0.05 and r50["lo"] > 0)
            b_ok = (rel >= 0.30) and (df[2] < 0) and (ds[1] >= -0.05)
            bar_rows[nm] = {"a": bool(a_ok), "b": bool(b_ok), "pass": bool(a_ok or b_ok), "froc25": r25, "froc50": r50, "fa_rel_reduction": float(rel), "fa_diff": df[:3], "sens_diff": ds[:3]}
    md += ["", f"Gate: M3 passed {sum(r['gate_m3'] for r in R)}/{n}, PU-Static certified {sum(r['gate_pu'] for r in R)}/{n}. Chosen gamma on `select`: " + ", ".join(f"{i} {res['patients'][i]['gamma']:g}" for i in ids) + ". |U| (fit-slice background windows): " + ", ".join(f"{i} {res['patients'][i]['nU']}" for i in ids) + ".", ""]
    if any("max_diff_vs_saved_m3" in r for r in R):
        md += [f"Baseline reproduction against the saved 06a scores: max |p - saved| = {max(r.get('max_diff_vs_saved_m3', 0.0) for r in R):.2e}.", ""]
    named = [i for i in NAMED if i in ids]
    if named:
        md += ["Named patients at tau = 0.5 (event sensitivity / FA per hour):", "", "| patient | gate (M3 / PU) | gamma | M3 | PU-Static | PU-Online | M3 + B4 | PU-Static + B4 | PU-Online + B4 |", "|---|---|---|---|---|---|---|---|---|"]
        for pid in named:
            k = ids.index(pid); cell = lambda c: f"{c['sens'][k, E.J5]:.2f} / {c['fa'][k, E.J5]:.2f}"
            md.append(f"| {pid} | {res['patients'][pid]['gate_m3']} / {res['patients'][pid]['gate_pu']} | {res['patients'][pid]['gamma']:g} | " + " | ".join(cell(c) for c in (C["M3 (locked baseline)"], C["PU-Static"], C["PU-Online"], CB["M3 (locked baseline) + B4"], CB["PU-Static + B4"], CB["PU-Online + B4"])) + " |")
        md.append("")
    full = {"ids": ids, "bar": bar_rows}
    return md, full


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cohorts", nargs="+", default=list(COHORTS)); ap.add_argument("--selfcheck-only", action="store_true"); ap.add_argument("--from-pickles", action="store_true", help="re-evaluate the saved per-patient scores (results/sprint/22a/*.pkl) without refitting"); a = ap.parse_args()
    sc = selfcheck()
    if a.selfcheck_only:
        return
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "22a").mkdir(exist_ok=True)
    allmd = [f"# Method 1: PU-Anchor (scripts/22a_pu_anchor.py)", "", f"Self-check before scoring: max analytic-vs-finite-difference gradient error {sc['max_grad_error']:.2e} (< 1e-6 required); gamma = 0 bit-identical to the library solver: {sc['gamma0_bit_identical_to_library']}; mean squared hinge on U at gamma 0 / 8 / 64: {sc['mean_hinge_sq_on_U_at_gamma_0_8_64']}.", ""]
    summary = {"selfcheck": sc}
    for key in a.cohorts:
        import pickle
        t0 = time.time(); res = pickle.loads((OUT / "22a" / f"{key}.pkl").read_bytes()) if a.from_pickles else run_cohort(key)
        if not a.from_pickles:
            (OUT / "22a" / f"{key}.pkl").write_bytes(pickle.dumps(res))
        md, full = evaluate(key, res, bar=key in ("cb", "lb", "ub"))
        allmd += md; summary[key] = full
        (OUT / "22a_report.md").write_text("\n".join(allmd) + "\n"); (OUT / "22a_summary.json").write_text(json.dumps(summary, indent=1, default=float))
        print("\n".join(md), flush=True); print(f"[{key}] done in {time.time() - t0:.0f}s", flush=True)
    chb = [k for k in ("cb", "lb", "ub") if k in summary]
    if len(chb) == 3:
        verdict = {}
        for var in ("PU-Static", "PU-Online"):
            verdict[var] = {k: summary[k]["bar"][var] for k in chb}
        ok = {v: sum(x["pass"] for x in d.values()) for v, d in verdict.items()}
        passed = any(n >= 2 for n in ok.values())
        allmd += ["## Verdict against the pre-registered bar", "", *[f"- {v}: encoders passing (a) or (b): {n}/3 ({', '.join(k + ('(a)' if d[k]['a'] else '') + ('(b)' if d[k]['b'] else '') for k in chb if d[k]['pass']) or 'none'})" for (v, d), n in zip(verdict.items(), ok.values())], f"- Method 1: **{'PASS' if passed else 'FAIL'}**", ""]
        summary["verdict"] = {"per_variant_pass_counts": ok, "pass": passed}
        (OUT / "22a_report.md").write_text("\n".join(allmd) + "\n"); (OUT / "22a_summary.json").write_text(json.dumps(summary, indent=1, default=float)); print("\n".join(allmd[-6:]))


if __name__ == "__main__":
    main()
