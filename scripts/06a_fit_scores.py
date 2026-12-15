#!/usr/bin/env python3
"""Seizure engineering, stage A (the slow stage): per patient, fit M0 / M1 / M2->M3 on the cached frozen embeddings for two feature sets and save the per-window seizure scores on the select and test slices.

feature sets
  single : h_t                                         (the published baseline features)
  ctx    : [h_t, h_t - h_{t-1}, mean(h_{t-2..t})]      strictly causal inside a contiguous recording (windows closer than 9 s; repeat-padded at a recording start, so the first diff is zero)
Both go through the same pipeline as 02_run_benchmark.py: per-dimension z-score from the OTHER subjects only, then the solver L2-normalises. The reference set keeps every seizure window and every `--ref-stride`-th non-seizure window
(for BOTH feature sets) to bound memory; the gate is the unchanged primary gate (certify slice, argmax decisions). Nothing here looks at the test slice except to score it."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
from steadystate.splits import SkipSubject, split_subject

GAP = 9.0  # windows are 8 s apart inside a recording; more than this is a file gap


def load_bm():
    spec = importlib.util.spec_from_file_location("bm", Path(__file__).with_name("02_run_benchmark.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["bm"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def seg_start(ts: np.ndarray) -> np.ndarray:
    """Index (in time order) of the first window of each window's contiguous recording."""
    new = np.r_[True, np.diff(ts) > GAP]
    return np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))


def ctx_features(h: np.ndarray, ts: np.ndarray) -> np.ndarray:
    ss = seg_start(ts); t = np.arange(len(ts))
    i1, i2 = np.maximum(t - 1, ss), np.maximum(t - 2, ss)
    return np.concatenate([h, h - h[i1], (h + h[i1] + h[i2]) / 3.0], axis=1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-stride", type=int, default=4)
    ap.add_argument("--feature-sets", nargs="+", default=["single", "ctx"])
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--beta", type=float, default=None, help="class-balance exponent for BOTH the global head and the patch (default: the library's 0.5 for the global head, and the patch picks among 0, .25, .5, .75, 1 on the select slice)")
    a = ap.parse_args()
    bm = load_bm()
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    # per-subject time-ordered features (full) and the reference subsample
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        ts, y, h = s.timestamp_sec[o], s.y[o], s.h_last[o].astype(np.float32)
        keep = (y == 1) | (np.arange(len(y)) % a.ref_stride == 0)
        S.append({"id": s.subject_id, "ts": ts, "y": y, "h": h, "ctx_ref": ctx_features(h, ts)[keep] if "ctx" in a.feature_sets else None, "h_ref": h[keep], "y_ref": y[keep]})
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
        y_ref = np.concatenate([S[j]["y_ref"] for j in others])
        for fs in a.feature_sets:
            ref = np.concatenate([S[j]["h_ref" if fs == "single" else "ctx_ref"] for j in others])
            mu, sd = ref.mean(0), ref.std(0) + 1e-6
            ref -= mu; ref /= sd
            X = ((tg["h"] if fs == "single" else ctx_features(tg["h"], tg["ts"])) - mu) / sd
            glob = fit_global_head(ref, y_ref, 2, **({} if a.beta is None else {"class_balance_beta": a.beta}))
            anchor = compute_anchor_stats(ref)
            del ref
            s_fit, s_sel, s_cer, s_tst = (glob.logits(X[ix]) for ix in (sp.fit, sp.select, sp.certify, sp.test))
            p0 = {k: glob.predict_proba(X[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
            m1 = fit_naive_probe(s_fit, X[sp.fit], tg["y"][sp.fit], 2)
            p1 = {"sel": m1.predict_proba(s_sel, X[sp.select]), "tst": m1.predict_proba(s_tst, X[sp.test])}
            m2 = fit_anchored_patch(s_fit, X[sp.fit], tg["y"][sp.fit], 2, anchor=anchor, s_base_val=s_sel, h_val=X[sp.select], y_val=tg["y"][sp.select], critical_classes=(1,), **({} if a.beta is None else {"betas": (a.beta,)}))
            p2 = {"sel": m2.predict_proba(s_sel, X[sp.select]), "cer": m2.predict_proba(s_cer, X[sp.certify]), "tst": m2.predict_proba(s_tst, X[sp.test])}
            cert = certify_patch(p0["cer"], p2["cer"], tg["y"][sp.certify], 2, ["non_seizure", "seizure"], policy)
            p3 = p2 if cert.passed else p0
            for head, pp in (("m0", p0), ("m1", p1), ("m3", p3)):
                for sl in ("sel", "tst"):
                    res[f"{fs}_{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
            res[f"{fs}_gate_passed"] = np.asarray(int(cert.passed))
            del X
        np.savez_compressed(out_path, **res)
        print(f"[done] {tg['id']} gate = {[int(res[f'{f}_gate_passed']) for f in a.feature_sets]}  test windows {len(sp.test)}", flush=True)


if __name__ == "__main__":
    main()
