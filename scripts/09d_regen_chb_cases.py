#!/usr/bin/env python3
"""Regenerate the per-window probabilities of chosen CHB-MIT cases, including the M1 naive probe that scripts/02_run_benchmark.py computes but does not dump.

Same pipeline as 02 (strict leave-one-subject-out global head, reference-cohort z-score from the other subjects only, forward-in-time fit / select / certify / test split with the >= 60 s guard from steadystate.splits, M1 = fit_naive_probe,
M2 = fit_anchored_patch, M3 = the certify gate then the patch or the global head), run for the listed subjects only, on CPU. Output per subject: p0/p1/p3 test probabilities (seizure class), certify slice for M0 and M3, labels, relative timestamps.
When --check-dir is given, p0/p3 are compared with the probabilities that 02 dumped for the same run (they must match); the event-level numbers are printed so they can be read against that run's per_subject.csv.
usage: python scripts/09d_regen_chb_cases.py --embeddings-dir <dir of chb*.npz> --subjects chb14 chb04 --out-dir <dir> [--check-dir <run>/probs]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steadystate import (CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe, fit_standalone_probe)  # noqa: F401
from steadystate.events import event_metrics
from steadystate.splits import split_subject


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True)
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--check-dir", type=Path, default=None)
    a = ap.parse_args()
    manifest = json.loads((a.embeddings_dir / "cohort_manifest.json").read_text())
    win = float(manifest.get("window_sec", 8.0)); n_classes = 2; crit = 1
    shards = {}
    for f in sorted(a.embeddings_dir.glob("chb*.npz")):
        d = np.load(f, allow_pickle=False)
        shards[str(d["subject_id"])] = {"h": d["h_last"].astype(np.float64), "y": d["y"].astype(np.int64), "sess": d["session_id"].astype(np.int64), "ts": d["timestamp_sec"].astype(np.float64)}
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(crit,), min_support_to_gate=3)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for sid in a.subjects:
        if sid not in shards:
            print(f"[skip] {sid}: no embeddings in {a.embeddings_dir}", flush=True); continue
        t = shards[sid]
        others = [s for k, s in shards.items() if k != sid]
        h_ref = np.concatenate([s["h"] for s in others]); y_ref = np.concatenate([s["y"] for s in others])
        sp = split_subject("events", t["ts"], t["y"], t["sess"], crit, None)
        fit, sel, cer, tst = sp.fit, sp.select, sp.certify, sp.test
        mu, sd = h_ref.mean(0), h_ref.std(0) + 1e-6
        h_ref = (h_ref - mu) / sd; h = (t["h"] - mu) / sd
        g = fit_global_head(h_ref, y_ref, n_classes); anchor = compute_anchor_stats(h_ref)
        s_fit, s_sel, s_cer, s_tst = (g.logits(h[i]) for i in (fit, sel, cer, tst))
        p0_cer, p0_tst = g.predict_proba(h[cer]), g.predict_proba(h[tst])
        p1_tst = fit_naive_probe(s_fit, h[fit], t["y"][fit], n_classes).predict_proba(s_tst, h[tst])
        m2 = fit_anchored_patch(s_fit, h[fit], t["y"][fit], n_classes, anchor=anchor, s_base_val=s_sel, h_val=h[sel], y_val=t["y"][sel], critical_classes=(crit,))
        p2_cer, p2_tst = m2.predict_proba(s_cer, h[cer]), m2.predict_proba(s_tst, h[tst])
        cert = certify_patch(p0_cer, p2_cer, t["y"][cer], n_classes, ["non_seizure", "seizure"], policy)
        p3_cer, p3_tst = (p2_cer, p2_tst) if cert.passed else (p0_cer, p0_tst)
        np.savez_compressed(a.out_dir / f"{sid}.npz", p0_cer=p0_cer, p0_tst=p0_tst, p1_tst=p1_tst, p3_cer=p3_cer, p3_tst=p3_tst, y_cer=t["y"][cer], y_tst=t["y"][tst], ts_tst=t["ts"][tst], gate_passed=np.asarray(int(cert.passed)), window_sec=np.asarray(win))
        msg = []
        for tag, p in (("m0", p0_tst), ("m1", p1_tst), ("m3", p3_tst)):
            em = event_metrics(t["ts"][tst], t["y"][tst], (p.argmax(1) == crit).astype(int), window_sec=win)  # 02's default 'merged' alarm mode, to compare with per_subject.csv
            msg.append(f"{tag}: sens {em.sensitivity:.3f} fa/h {em.fa_per_hour:.3f}")
        line = f"{sid} gate={int(cert.passed)} events={em.n_events} " + " | ".join(msg)
        if a.check_dir is not None and (a.check_dir / f"{sid}.npz").exists():
            s = np.load(a.check_dir / f"{sid}.npz", allow_pickle=True)
            line += f" | saved p0 max|d|={np.abs(s['p0_tst'] - p0_tst).max():.2e} p3 max|d|={np.abs(s['p3_tst'] - p3_tst).max():.2e}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
