#!/usr/bin/env python3
"""HN-critique ablation 1, CHB-MIT half: a CLASS-BALANCED naive probe (M1_bal), scored on the exact splits and pipeline of 06a_fit_scores.py (single-window features, ref-stride 1).

Critique: "your naive probe M1 is unweighted logistic regression on 99.6%-negative data, of course it collapses; what if you pass class_weight='balanced'?"

Arms saved per patient in the 06a npz format (so 13_dense_persistence / 16_compare_froc / 06b_levers read them unchanged by pointing SCORE at the arm):
  m0      global leave-one-subject-out head (reproduced from 06a)
  m1      the published naive probe: unweighted, residual on M0's logits (reproduced from 06a)
  m1s     unweighted standalone probe on the patient's fit slice alone (no M0 underneath)
  m1bal   NEW: standalone probe, class-balanced (w_c ~ 1/n_c, mean 1), plain L2, no M0 base, no C_anchor, no gate     <- the critique's arm
  m1rbal  NEW: the same balanced probe as a residual on M0's logits (isolates what C_anchor + the beta search + the gate add on top of "just balance the classes")
  m3      anchored patch + fail-closed gate (reproduced from 06a)
No hyperparameter is tuned for the new arms: lambda_l2 = 1e-3, the same value M1 uses. Nothing here reads the test slice except to score it.

usage: python scripts/24a_balanced_probe_scores.py --embeddings-dir <encoder>/chb-mit --out-dir <dir>"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
from steadystate.solver import FittedPatch, _class_sample_weights, _l2_normalize, _solve_multinomial_lbfgs
from steadystate.splits import SkipSubject, split_subject


def load_bm():
    spec = importlib.util.spec_from_file_location("bm", Path(__file__).with_name("02_run_benchmark.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["bm"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def fit_balanced_probe(s_base_fit: np.ndarray, h_fit: np.ndarray, y_fit: np.ndarray, n_classes: int, *, residual: bool, lambda_l2: float = 1e-3) -> FittedPatch:
    """Class-balanced per-patient probe. residual=False: standalone (the global logits drop out via an infinite base temperature, as in fit_standalone_probe); residual=True: an offset on M0's logits (as fit_naive_probe).
    Balanced = inverse-frequency weights over the classes present in the fit slice, normalised to mean 1 (what sklearn's class_weight='balanced' encodes, up to the overall scale)."""
    t0 = time.perf_counter()
    hn = _l2_normalize(h_fit)
    sw = _class_sample_weights(y_fit, n_classes, 1.0)
    off = np.asarray(s_base_fit, dtype=np.float64) if residual else np.zeros((len(y_fit), n_classes), dtype=np.float64)
    dw, db = _solve_multinomial_lbfgs(hn, y_fit, n_classes, s_offset=off, sample_w=sw, lambda_l2=lambda_l2)
    return FittedPatch(mode="option_linear", delta_w=dw, bias=db, base_temperature=1.0 if residual else float("inf"), temperature=1.0, beta=1.0, lambda_l2=lambda_l2, lambda_anchor=0.0, fit_ms=(time.perf_counter() - t0) * 1000.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--patients", nargs="*", default=None)
    a = ap.parse_args()
    bm = load_bm()
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        S.append({"id": s.subject_id, "ts": s.timestamp_sec[o], "y": s.y[o], "h": s.h_last[o].astype(np.float32)})
    y_all = [x["y"] for x in S]
    for i, tg in enumerate(S):
        if a.patients and tg["id"] not in a.patients:
            continue
        out_path = a.out_dir / f"{tg['id']}.npz"
        if out_path.exists():
            continue
        try:
            sp = split_subject("events", tg["ts"], tg["y"], np.zeros(len(tg["y"]), int), 1, None)
        except SkipSubject as why:
            print(f"[skip] {tg['id']}: {why}", flush=True); continue
        res = {"ts_sel": tg["ts"][sp.select], "y_sel": tg["y"][sp.select], "ts_tst": tg["ts"][sp.test], "y_tst": tg["y"][sp.test], "ts_cer": tg["ts"][sp.certify], "y_cer": tg["y"][sp.certify], "window_sec": np.asarray(float(manifest.get("window_sec", 8.0)))}
        others = [j for j in range(len(S)) if j != i]
        ref = np.concatenate([S[j]["h"] for j in others]); y_ref = np.concatenate([y_all[j] for j in others])
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        ref -= mu; ref /= sd
        X = (tg["h"] - mu) / sd
        glob = fit_global_head(ref, y_ref, 2)
        anchor = compute_anchor_stats(ref)
        del ref
        s_fit, s_sel, s_cer, s_tst = (glob.logits(X[ix]) for ix in (sp.fit, sp.select, sp.certify, sp.test))
        yf = tg["y"][sp.fit]
        p0 = {k: glob.predict_proba(X[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
        probes = {
            "m1": fit_naive_probe(s_fit, X[sp.fit], yf, 2),
            "m1bal": fit_balanced_probe(s_fit, X[sp.fit], yf, 2, residual=False),
            "m1rbal": fit_balanced_probe(s_fit, X[sp.fit], yf, 2, residual=True),
        }
        # the unweighted standalone probe (06a does not save it): reuse the library's own fit via the same container
        from steadystate import fit_standalone_probe  # noqa: PLC0415
        probes["m1s"] = fit_standalone_probe(X[sp.fit], yf, 2)
        m2 = fit_anchored_patch(s_fit, X[sp.fit], yf, 2, anchor=anchor, s_base_val=s_sel, h_val=X[sp.select], y_val=tg["y"][sp.select], critical_classes=(1,))
        p2 = {"sel": m2.predict_proba(s_sel, X[sp.select]), "cer": m2.predict_proba(s_cer, X[sp.certify]), "tst": m2.predict_proba(s_tst, X[sp.test])}
        cert = certify_patch(p0["cer"], p2["cer"], tg["y"][sp.certify], 2, ["non_seizure", "seizure"], policy)
        p3 = p2 if cert.passed else p0
        heads = {"m0": p0, "m3": p3}
        for name, pt in probes.items():
            heads[name] = {"sel": pt.predict_proba(s_sel, X[sp.select]), "tst": pt.predict_proba(s_tst, X[sp.test])}
        for head, pp in heads.items():
            for sl in ("sel", "tst"):
                res[f"single_{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
        res["single_gate_passed"] = np.asarray(int(cert.passed))
        del X
        np.savez_compressed(out_path, **res)
        print(f"[done] {tg['id']} gate = {int(res['single_gate_passed'])}  test windows {len(sp.test)}", flush=True)


if __name__ == "__main__":
    main()
