#!/usr/bin/env python3
"""Cohort-warm-started Mondrian ACI on dumped CHB-MIT probabilities (run 02_run_benchmark.py --dump-probs first).

The seizure-class non-conformity buffer is seeded with the global head's seizure scores on the OTHER subjects (leave-one-subject-out: no target leakage), then the target's own certify seizure scores and its online stream are added.
The non-seizure class uses the target's own certify slice (hundreds of windows). Sweeps alpha_seizure. Reported: strict seizure-window miscoverage (true class not in the set), seizure-event coverage (>= 1 window of the event
covered), overall abstention, and how many missed seizure windows were EMPTY sets (the gap to the 'handled' number, which counts empty sets as flagged). The reference scores are strictly out-of-fold: the other subjects are split into 5 folds by subject and each fold is scored by a global head fit on the remaining folds (the in-sample variant is available with --ref-key ref_p0_scores_by_class). Two streams: the global head (consistent with the warm start) and the M3 head (the deployed one)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steadystate import AdaptiveConformalRiskController, MondrianConformalRiskController
from steadystate.events import _runs

CRIT = 1


def run_stream(ctrl, probs, y):
    cov = np.zeros(len(y), bool); ab = np.zeros(len(y), bool); empty = np.zeros(len(y), bool)
    for t in range(len(y)):
        s, a = ctrl.predict_set(probs[t])
        ab[t] = a; empty[t] = len(s) == 0
        cov[t] = ctrl.update(probs[t], int(y[t]), s)
    return cov, ab, empty


def score(cov, ab, empty, y, ts):
    pos = np.where(y == CRIT)[0]
    out = {"abstain": float(ab.mean()), "n_sz": len(pos)}
    if len(pos) == 0:
        return out | {"sz_miscov": np.nan, "ev_cov": np.nan, "sz_empty_share_of_miss": np.nan, "abstain_nonsz_per_h": np.nan}
    miss = ~cov[pos]
    out["sz_miscov"] = float(miss.mean())
    out["sz_empty_share_of_miss"] = float(empty[pos][miss].mean()) if miss.any() else np.nan
    order = np.argsort(ts[pos], kind="stable")
    runs = _runs(ts[pos][order], 60.0)
    out["ev_cov"] = float(np.mean([cov[pos][order][a : b + 1].any() for a, b in runs]))
    hours = (len(y) * 8.0) / 3600.0
    out["abstain_nonsz_per_h"] = float(ab[y != CRIT].sum() / hours)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ref-key", default="ref_oof_scores_by_class", help="ref_oof_scores_by_class (strictly out-of-fold, default) or ref_p0_scores_by_class (in-sample global head)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.15])
    a = ap.parse_args()
    rows = []
    for f in sorted(a.probs_dir.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        y, ts = d["y_tst"], d["ts_tst"]
        ref = np.asarray(d[a.ref_key][CRIT], float)
        for stream in ("p0", "p3"):
            pc, pt = d[f"{stream}_cer"], d[f"{stream}_tst"]
            variants = {"marginal_aci": AdaptiveConformalRiskController(alpha_target=0.05)}
            variants["marginal_aci"].calibrate(pc, d["y_cer"])
            m = MondrianConformalRiskController(2, alpha_target=0.05, class_window={CRIT: 20000}); m.calibrate(pc, d["y_cer"]); variants["mondrian_cold(a=.05)"] = m
            for al in a.alphas:
                w = MondrianConformalRiskController(2, alpha_target=0.05, class_alpha={CRIT: al}, class_window={CRIT: 20000})
                w.warm_start(CRIT, ref); w.calibrate(pc, d["y_cer"]); variants[f"mondrian_warm(a_sz={al:.2f})"] = w
            for name, ctrl in variants.items():
                cov, ab, empty = run_stream(ctrl, pt, y)
                rows.append({"subject": f.stem, "stream": stream, "variant": name, **score(cov, ab, empty, y, ts)})
    summ = {}
    for stream in ("p0", "p3"):
        for name in dict.fromkeys(r["variant"] for r in rows):
            rs = [r for r in rows if r["stream"] == stream and r["variant"] == name]
            summ[f"{stream}/{name}"] = {k: float(np.nanmean([r[k] for r in rs])) for k in ("sz_miscov", "ev_cov", "abstain", "abstain_nonsz_per_h", "sz_empty_share_of_miss")} | {"n_subjects": len(rs)}
    print(f"{'stream/variant':42s} sz_miscov  ev_cov  abstain  abst_nonsz/h  empty_share_of_miss")
    for k, v in summ.items():
        print(f"{k:42s} {v['sz_miscov']:9.3f} {v['ev_cov']:7.3f} {v['abstain']:8.3f} {v['abstain_nonsz_per_h']:12.1f} {v['sz_empty_share_of_miss']:12.3f}")
    if a.out:
        a.out.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
