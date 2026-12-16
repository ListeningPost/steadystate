#!/usr/bin/env python3
"""HN-critique item 2: a TWO-seizure calibration mode with cohort-frozen hyperparameters, on CHB-MIT.

Critique: "requiring 3 annotated seizures (fit = Sz1, select = Sz2, certify = Sz3) before SteadyState activates is too slow and excludes patients."

Protocol (no per-patient select slice, so no per-patient hyperparameter tuning):
  fit      = everything through the end of seizure 1
  certify  = (seizure 1 + 60 s guard) through the end of seizure 2     <- the gate (unchanged policy) reads this slice
  test     = everything after seizure 2 + 60 s guard
  eligible = patients with >= 3 seizure events (the 4-way protocol needs >= 4)
Hyperparameters (beta, lambda_l2, lambda_anchor: the library's own grid) are FROZEN from other patients only:
  patients are put in K folds; for the fold F of a target patient, each candidate configuration is scored on the patients of every OTHER fold Fp by fitting it on that patient's fit slice and scoring its certify slice with the library's own
  select objective (macro-F1 minus the 4x critical / 1x other class-recall-drop penalty against the base head), the base head being trained WITHOUT fold F and WITHOUT fold Fp. The configuration with the best mean score is used for every patient of F.
  The target patient's data (windows, labels, and any head trained on them) never enters the choice: asserted below by tracking every patient touched.
Temperature: the library fits a post-patch temperature on a tail of the patient's own fit slice (no select slice exists); it does not change the argmax.
Nothing in src/steadystate is modified.

Saved per patient (06a-compatible keys): ts_tst, y_tst, single_m0_tst, single_m3_tst, ts_cer, y_cer, window_sec, common_tst (test windows after seizure 3 + 60 s: the exact test stream of the 4-way protocol; empty for 3-event patients), single_gate_passed, cfg.

usage: python scripts/25a_two_event_scores.py --embeddings-dir <encoder>/chb-mit --out-dir <dir> [--folds 6]"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head
from steadystate.solver import _class_sample_weights, _l2_normalize, _macro_f1, _solve_multinomial_lbfgs
from steadystate.splits import GUARD_SEC, SkipSubject, _need, _window, rare_events

BETAS, L2S, ANCS = (0.0, 0.25, 0.5, 0.75, 1.0), (1e-3, 1e-2, 1e-1), (0.0, 0.05, 0.25, 1.0)  # the library's defaults
GRID = [(b, l, a) for b in BETAS for l in L2S for a in ANCS]


def load_bm():
    spec = importlib.util.spec_from_file_location("bm", Path(__file__).with_name("02_run_benchmark.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["bm"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def split_two_event(ts: np.ndarray, y: np.ndarray, guard: float = GUARD_SEC):
    """ts is time-sorted. Returns (fit, certify, test, common_mask_over_test, n_events)."""
    order = np.arange(len(ts))
    ev = rare_events(ts, y, 1)
    if len(ev) < 3:
        raise SkipSubject(f"{len(ev)} rare events (need 3: two to calibrate, at least one to test)")
    e1, e2 = ev[0][1], ev[1][1]
    fit, cer, tst = _window(order, ts, -np.inf, e1), _window(order, ts, e1 + guard, e2), _window(order, ts, e2 + guard, np.inf)
    _need("fit", fit, 50); _need("certify", cer, 20); _need("test", tst, 50)
    common = (ts[tst] > ev[2][1] + guard) if len(ev) >= 4 else np.zeros(len(tst), bool)
    return fit, cer, tst, common, len(ev)


def config_score(s_fit, h_fit, y_fit, s_cer, h_cer, y_cer, anchor, cfg) -> float:
    """The library's own select objective (solver.fit_anchored_patch), evaluated on a certify slice for one configuration."""
    beta, l2, la = cfg
    sw = _class_sample_weights(y_fit, 2, beta=beta)
    dw, db = _solve_multinomial_lbfgs(_l2_normalize(h_fit), y_fit, 2, s_offset=s_fit, sample_w=sw, lambda_l2=l2, c_anchor=anchor.covariance, lambda_anchor=la, max_iter=80)
    pred = np.argmax(s_cer + _l2_normalize(h_cer) @ dw.T + db, axis=-1)
    mf1, rec = _macro_f1(y_cer, pred, 2)
    _, base_rec = _macro_f1(y_cer, np.argmax(s_cer, axis=-1), 2)
    pen = 0.0
    for c in range(2):
        if np.isnan(base_rec[c]) or np.isnan(rec[c]):
            continue
        drop = base_rec[c] - rec[c]
        if drop > 0:
            pen += (4.0 if c == 1 else 1.0) * drop
    return float(mf1 - pen)


class Cohort:
    def __init__(self, shards, folds_k: int, ref_stride: int):
        self.S = {}
        for s in shards:
            o = np.argsort(s.timestamp_sec, kind="stable")
            self.S[s.subject_id] = {"ts": s.timestamp_sec[o], "y": s.y[o], "h": s.h_last[o].astype(np.float32)}
        self.elig, self.skipped = {}, {}
        for pid, d in self.S.items():
            try:
                self.elig[pid] = split_two_event(d["ts"], d["y"])
            except SkipSubject as why:
                self.skipped[pid] = str(why)
        ids = sorted(self.elig)
        self.fold = {pid: i % folds_k for i, pid in enumerate(ids)}
        self.K, self.stride = folds_k, ref_stride
        self._head, self._vec = {}, {}

    def _ref(self, exclude: set[str], stride: int):
        hs, ys = [], []
        for pid, d in self.S.items():
            if pid in exclude:
                continue
            self.touched.add(pid)
            keep = (d["y"] == 1) | (np.arange(len(d["y"])) % stride == 0)
            hs.append(d["h"][keep]); ys.append(d["y"][keep])
        return np.concatenate(hs), np.concatenate(ys)

    def pair_head(self, a: int, b: int):
        key = frozenset((a, b))
        excl = {pid for pid, f in self.fold.items() if f in key}
        self.touched |= set(self.S) - excl  # every patient whose data trains this head (also when the head is cached)
        if key not in self._head:
            ref, y = self._ref(excl, self.stride)
            mu, sd = ref.mean(0), ref.std(0) + 1e-6
            ref = (ref - mu) / sd
            self._head[key] = (mu, sd, fit_global_head(ref, y, 2), compute_anchor_stats(ref))
        return self._head[key]

    def patient_vector(self, p: str, target_fold: int) -> np.ndarray:
        """Score of every configuration on patient p (fold Fp != target fold) using a head trained without the target fold and without Fp."""
        key = (frozenset((target_fold, self.fold[p])), p)
        if key not in self._vec:
            mu, sd, glob, anchor = self.pair_head(target_fold, self.fold[p])
            self.touched.add(p)
            d = self.S[p]; fit, cer, _, _, _ = self.elig[p]
            X = (d["h"] - mu) / sd
            s_fit, s_cer = glob.logits(X[fit]), glob.logits(X[cer])
            self._vec[key] = np.array([config_score(s_fit, X[fit], d["y"][fit], s_cer, X[cer], d["y"][cer], anchor, cfg) for cfg in GRID])
        return self._vec[key]

    def choose(self, target_fold: int):
        """Frozen configuration for every patient of `target_fold`, chosen from patients of other folds only."""
        self.touched: set[str] = set()
        members = {pid for pid, f in self.fold.items() if f == target_fold}
        vecs = [self.patient_vector(p, target_fold) for p, f in self.fold.items() if f != target_fold]
        assert not (self.touched & members), f"LEAK: hyperparameter choice for fold {target_fold} touched {sorted(self.touched & members)}"
        mean = np.mean(vecs, axis=0)
        return GRID[int(np.argmax(mean))], float(mean.max()), len(vecs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=6); ap.add_argument("--cv-ref-stride", type=int, default=4, help="reference subsample for the hyperparameter-search heads only (the deployed head uses stride 1)")
    ap.add_argument("--patients", nargs="*", default=None)
    a = ap.parse_args()
    bm = load_bm()
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    co = Cohort(shards, a.folds, a.cv_ref_stride)
    print(f"eligible (>= 3 events): {len(co.elig)}; skipped: {co.skipped}", flush=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    chosen = {}
    for f in range(a.folds):
        cfg, sc, n = co.choose(f)
        chosen[f] = cfg
        print(f"[cv] fold {f} ({sorted(p for p, ff in co.fold.items() if ff == f)}): beta={cfg[0]} l2={cfg[1]} anchor={cfg[2]} (mean score {sc:.3f} over {n} source patients; target fold untouched)", flush=True)
    for pid in sorted(co.elig):
        if a.patients and pid not in a.patients:
            continue
        out = a.out_dir / f"{pid}.npz"
        if out.exists():
            continue
        d = co.S[pid]; fit, cer, tst, common, n_ev = co.elig[pid]
        ref, y_ref = co._ref({pid}, 1)
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        ref -= mu; ref /= sd
        glob = fit_global_head(ref, y_ref, 2); anchor = compute_anchor_stats(ref)
        del ref
        X = (d["h"] - mu) / sd
        s_fit, s_cer, s_tst = (glob.logits(X[ix]) for ix in (fit, cer, tst))
        beta, l2, la = chosen[co.fold[pid]]
        patch = fit_anchored_patch(s_fit, X[fit], d["y"][fit], 2, anchor=anchor, betas=(beta,), lambdas_l2=(l2,), lambdas_anchor=(la,), critical_classes=(1,))
        p0_cer, p0_tst = glob.predict_proba(X[cer]), glob.predict_proba(X[tst])
        p2_cer, p2_tst = patch.predict_proba(s_cer, X[cer]), patch.predict_proba(s_tst, X[tst])
        cert = certify_patch(p0_cer, p2_cer, d["y"][cer], 2, ["non_seizure", "seizure"], policy)
        p3_tst = p2_tst if cert.passed else p0_tst
        np.savez_compressed(out, ts_tst=d["ts"][tst], y_tst=d["y"][tst], ts_cer=d["ts"][cer], y_cer=d["y"][cer], window_sec=np.asarray(float(manifest.get("window_sec", 8.0))), common_tst=common,
                            single_m0_tst=p0_tst[:, 1].astype(np.float32), single_m3_tst=p3_tst[:, 1].astype(np.float32), single_gate_passed=np.asarray(int(cert.passed)), cfg=np.asarray(chosen[co.fold[pid]]), n_events=np.asarray(n_ev), fold=np.asarray(co.fold[pid]))
        print(f"[done] {pid} events={n_ev} fold={co.fold[pid]} gate={int(cert.passed)} test windows {len(tst)} (common with the 4-way test: {int(common.sum())})", flush=True)
        del X


if __name__ == "__main__":
    main()
