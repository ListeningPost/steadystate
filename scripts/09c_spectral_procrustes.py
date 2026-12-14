#!/usr/bin/env python3
"""Track A3: unpaired top-k spectral Wasserstein-Procrustes alignment vs per-subject unlabeled z-score / CORAL vs raw M0. CPU only.

Stage 1 per target subject (labels of the target are used ONLY to score, and, on the select slice, to choose (k, alpha)):
  features  LOSO z-score (other subjects), L2-normalised, exactly as the solver sees them. C_anchor = their second moment (the bundle's anchor).
  methods   raw | zscore (target-FIT mean / variance shrunk 50% to the reference's unit variance) | coral (whiten the target-FIT covariance, recolour with the reference covariance, shrunk) |
            procK{k}A{a}: U_k = top-k eigenvectors of C_anchor; Q fitted on the target's UNLABELED FIT windows only (Sinkhorn OT between Z_fit = H_fit U_k and a random reference cloud H_ref U_k, then orthogonal Procrustes,
            8 rounds, started at Q = I), shrunk Q_s = (1-a) I + a Q, projected back to SO(k) by polar decomposition with det = +1; H_aligned = H + (H U_k)(Q_s - I) U_k^T (the complement of span(U_k) is untouched).
  scoring   the frozen LOSO M0 (never refit on the target) on every method's features: probabilities on the select and test slices are saved.
  CHB-MIT   the 18 patients use the benchmark split; the 6 with < 4 seizures have no split, so the first 25% of their stream is the unlabeled prefix and the rest (after a 60 s guard) is scored.
  Sleep-EDF fit = the first {5, 30} minutes of night 1, score night 2; select = the benchmark's select slice of night 1.
Stage `--ladder`: for the selected method, rebuild the M2 -> M3 ladder on the aligned windows (patch fitted on aligned FIT, certified on aligned CERTIFY) and save M3 probabilities (the few-shot test)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head
from steadystate.splits import SkipSubject, split_subject

KS, ALPHAS = (16, 32, 64), (0.5, 1.0)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def sinkhorn(cost, eps, iters=60):
    n, m = cost.shape; la, lb = -np.log(n) * np.ones(n), -np.log(m) * np.ones(m); f, g = np.zeros(n), np.zeros(m); lk = -cost / eps
    for _ in range(iters):
        f = la - logsumexp(lk + g[None, :], axis=1); g = lb - logsumexp(lk + f[:, None], axis=0)
    return np.exp(lk + f[:, None] + g[None, :])


def wasserstein_procrustes(Zs, Zr, rounds=8):
    k = Zs.shape[1]; Q = np.eye(k)
    for _ in range(rounds):
        Zq = Zs @ Q; cost = (Zq ** 2).sum(1)[:, None] + (Zr ** 2).sum(1)[None, :] - 2 * Zq @ Zr.T
        P = sinkhorn(cost, 0.1 * cost.mean()); U, _, Vt = np.linalg.svd(Zs.T @ P @ Zr); Q = U @ Vt
    return Q


def shrink_so(Q, a):
    U, _, Vt = np.linalg.svd((1 - a) * np.eye(len(Q)) + a * Q); R = U @ Vt
    if np.linalg.slogdet(R)[0] < 0:  # slogdet: numpy+Accelerate raises a spurious divide-by-zero warning from det on larger matrices
        U[:, -1] *= -1; R = U @ Vt
    return R


def zscore_target(X, fit):
    mu = X[fit].mean(0); var = 0.5 * X[fit].var(0) + 0.5; return (X - mu) / np.sqrt(var)


def coral_target(X, fit, cov_ref, lam=0.1):
    def msqrt(C, p):
        w, V = np.linalg.eigh(C); return (V * np.maximum(w, 1e-9) ** p) @ V.T
    d = X.shape[1]; Cs = np.cov(X[fit].T) * (1 - lam) + lam * np.eye(d); Cr = cov_ref * (1 - lam) + lam * np.eye(d)
    return (X - X[fit].mean(0)) @ (msqrt(Cs, -0.5) @ msqrt(Cr, 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["chb", "sleep"], required=True); ap.add_argument("--embeddings-dir", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--calib-minutes", type=float, default=None); ap.add_argument("--ref-stride", type=int, default=4); ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--ladder-method", default=None, help="stage 2: rebuild M2->M3 on this method's aligned features (CHB-MIT, 18 patients)")
    a = ap.parse_args(); bm = _load("bm", "02_run_benchmark.py")
    shards, manifest = bm.load_cohort(a.embeddings_dir); a.out_dir.mkdir(parents=True, exist_ok=True)
    option_keys = list(shards[0].option_keys); nc = len(option_keys); crit = tuple(int(c) for c in manifest.get("critical_classes", [1])); protocol = "events" if a.task == "chb" else "session"
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=crit, min_support_to_gate=3)
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable"); S.append({"id": s.subject_id, "ts": s.timestamp_sec[o], "y": s.y[o], "sess": s.session_id[o], "h": s.h_last[o].astype(np.float32)})
    rng = np.random.default_rng(0)
    for i, tg in enumerate(S):
        out_path = a.out_dir / f"{tg['id']}.npz"
        if out_path.exists() or (a.patients and tg["id"] not in a.patients):
            continue
        ts, y, h = tg["ts"], tg["y"], tg["h"]; n = len(y)
        slc = np.full(n, -1, np.int8); split_ok = True
        try:
            sp = split_subject(protocol, ts, y, tg["sess"], crit[0], a.calib_minutes)
            for v, ix in enumerate((sp.fit, sp.select, sp.certify, sp.test)):
                slc[ix] = v
            fit = sp.fit
        except SkipSubject:
            split_ok = False; cut = int(0.25 * n); fit = np.arange(cut); slc[np.where(ts > ts[cut - 1] + 60.0)[0]] = 3
        if a.ladder_method and not split_ok:
            continue
        others = [j for j in range(len(S)) if j != i]
        ref = np.concatenate([S[j]["h"][:: a.ref_stride] for j in others]); y_ref = np.concatenate([S[j]["y"][:: a.ref_stride] for j in others])
        mu, sd = ref.mean(0), ref.std(0) + 1e-6; ref -= mu; ref /= sd; X = ((h - mu) / sd).astype(np.float64)
        glob = fit_global_head(ref, y_ref, nc); anchor = compute_anchor_stats(ref)
        Hn = l2n(X); evals, evecs = np.linalg.eigh(anchor.covariance); ridx = rng.choice(len(ref), min(1500, len(ref)), replace=False); Hr = l2n(ref[ridx].astype(np.float64))
        fsub = fit[rng.choice(len(fit), min(1500, len(fit)), replace=False)] if len(fit) else fit
        feats = {"raw": X, "zscore": zscore_target(X, fit), "coral": coral_target(X, fit, np.cov(ref[ridx].T))}
        for k in KS:
            U = evecs[:, -k:][:, ::-1]; Q = wasserstein_procrustes(Hn[fsub] @ U, Hr @ U)
            for al in ALPHAS:
                R = shrink_so(Q, al); feats[f"proc{k}A{al}"] = Hn + (Hn @ U) @ (R - np.eye(k)) @ U.T
        if a.ladder_method:
            Xa = feats[a.ladder_method]; sel, cer, tst = (np.where(slc == v)[0] for v in (1, 2, 3))
            s_fit, s_sel, s_cer = (glob.logits(Xa[ix]) for ix in (fit, sel, cer))
            m2 = fit_anchored_patch(s_fit, Xa[fit], y[fit], nc, anchor=anchor, s_base_val=s_sel, h_val=Xa[sel], y_val=y[sel], critical_classes=crit)
            p0c = glob.predict_proba(Xa[cer]); p2c = m2.predict_proba(s_cer, Xa[cer]); cert = certify_patch(p0c, p2c, y[cer], nc, option_keys, policy)
            P0 = glob.predict_proba(Xa); P3 = m2.predict_proba(glob.logits(Xa), Xa) if cert.passed else P0
            res = {"ts_sel": ts[sel], "y_sel": y[sel], "ts_tst": ts[tst], "y_tst": y[tst], "window_sec": np.asarray(float(manifest.get("window_sec", 8.0))), "gate": np.asarray(int(cert.passed))}
            for sl, ix in (("sel", sel), ("tst", tst)):
                res[f"m3_{sl}"] = P3[ix][:, 1] if nc == 2 else P3[ix]; res[f"m0_{sl}"] = P0[ix][:, 1] if nc == 2 else P0[ix]
            np.savez_compressed(out_path, **res); print(f"[ladder {a.ladder_method}] {tg['id']} gate={int(cert.passed)}", flush=True); continue
        res = {"ts_sel": ts[slc == 1], "y_sel": y[slc == 1], "ts_tst": ts[slc == 3], "y_tst": y[slc == 3], "window_sec": np.asarray(float(manifest.get("window_sec", 8.0))), "split_ok": np.asarray(int(split_ok)), "n_fit": np.asarray(len(fit))}
        for name, F in feats.items():
            P = glob.predict_proba(F)
            for sl, v in (("sel", 1), ("tst", 3)):
                res[f"{name}_{sl}"] = (P[slc == v][:, 1] if nc == 2 else P[slc == v]).astype(np.float32)
        np.savez_compressed(out_path, **res); print(f"[done] {tg['id']} split_ok={int(split_ok)} fit={len(fit)}", flush=True)


if __name__ == "__main__":
    main()
