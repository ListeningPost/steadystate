#!/usr/bin/env python3
"""Helper 1 parity gate (mandatory before any method). Reproduces the locked single-window M3 valid-FROC on CHB-MIT with `_eval_common`:
  CBraMod n=17: 0.396 / 0.471 / 0.506   universal-brain n=18: 0.557 / 0.583 / 0.620   (LaBraM n=18: 0.349 / 0.375 / 0.412 from the earlier report, informational)
at mean FA/h <= 0.25 / 0.35 / 0.50. Two checks per encoder:
  (1) harness: the saved 06a scores (results/eng/*_scores_s1) through `_eval_common.froc_curves` / `froc_stat`;
  (2) pipeline: the LOSO fit recomputed from the cached embeddings through `_eval_common.build_loso_ctx` / `fit_m3` and compared window by window with the saved scores.
Also verifies the event-sparse B4 watchdog against the 06b loop. Tolerance 1e-4 on the FROC numbers; the script exits non-zero on a larger discrepancy.
usage: python scripts/22_helper1_parity.py --encoders cb lb ub [--skip-recompute]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _eval_common as E  # noqa: E402

DATA = Path.home() / "steadystate-data"
ENC = {"cb": ("CBraMod", DATA / "embeddings/cbramod/chb-mit", DATA / "results/eng/cb_scores_s1", (0.396, 0.471, 0.506)),
       "lb": ("LaBraM", DATA / "combined/labram/chb-mit", DATA / "results/eng/lb_scores_s1", (0.349, 0.375, 0.412)),
       "ub": ("universal-brain", DATA / "combined/universal-brain/chb-mit", DATA / "results/eng/ub_scores_s1", (0.557, 0.583, 0.620))}
OUT = Path(__file__).resolve().parents[1] / "results/sprint"


def saved_streams(d: Path):
    S, sc, fb = [], [], []
    for f in sorted(d.glob("chb*.npz")):
        z = np.load(f, allow_pickle=False)
        S.append(E.stream(z["ts_tst"], z["y_tst"], float(z["window_sec"]), f.stem)); sc.append(z["single_m3_tst"]); fb.append(z["single_m0_tst"])
    return S, sc, fb


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--encoders", nargs="+", default=["cb", "lb", "ub"]); ap.add_argument("--skip-recompute", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); res: dict = {}; bad = False
    # watchdog equivalence on real streams
    S, sc, fb = saved_streams(ENC["cb"][2]); nchk = 0; mism = 0
    for s, m3, m0 in zip(S, sc, fb):
        for tau in E.TAUS[::6]:
            for k in (2, 3):
                o1, a1 = E.watchdog_b4(m3 > tau, m0 > 0.5, s["ts"], k); o2, a2 = E.watchdog_reference(m3 > tau, m0 > 0.5, s["ts"], k); nchk += 1; mism += int(not (np.array_equal(o1, o2) and a1 == a2))
    print(f"[watchdog] fast vs 06b loop: {nchk} stream/tau/K cases, {mism} mismatches", flush=True); res["watchdog_cases"], res["watchdog_mismatches"] = nchk, mism
    bad |= mism > 0
    for e in a.encoders:
        name, emb, saved, target = ENC[e]
        t0 = time.time(); S, sc, fb = saved_streams(saved); c = E.froc_curves(S, sc)
        v = tuple(E.froc_stat(c, None, b) for b in E.BUDGETS)
        res[e] = {"name": name, "n_saved": len(S), "ids": [s["id"] for s in S], "harness_saved_scores": v, "target": target}
        print(f"[{name}] (1) harness on saved scores, n={len(S)}: " + " / ".join(f"{x:.4f}" for x in v) + f"   locked {target}   ({time.time() - t0:.0f}s)", flush=True)
        if len(S) != (17 if e == "cb" else 18):
            print(f"  note: n={len(S)}");
        if e != "lb":
            bad |= max(abs(x - t) for x, t in zip(v, target)) > 5e-4 + 0.0  # the locked numbers are quoted to 3 decimals
        if a.skip_recompute:
            continue
        shards = E.load_cohort_shards(emb)
        P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "window_sec": s["window_sec"], "X": s["h_last"]} for s in shards]
        res[e]["shard_dir"] = str(E.find_shard_dir(emb)); res[e]["n_shards"] = len(P); res[e]["window_sec"] = shards[0]["window_sec"]
        S2, sc2, fb2, maxdiff = [], [], [], {}
        for i, p in enumerate(P):
            sp = E.patient_split(p)
            if sp is None:
                print(f"  [skip] {p['id']}: {E.skip_reason(p)}", flush=True); res[e].setdefault("skipped", {})[p["id"]] = E.skip_reason(p); continue
            t1 = time.time(); ctx = E.build_loso_ctx(P, i, cache=OUT / "cache" / e); out = E.fit_m3(ctx, p["X"], p["y"], sp)
            S2.append(E.slice_streams(p, sp, "tst")); sc2.append(out["m3_tst"]); fb2.append(out["m0_tst"])
            sv = np.load(saved / f"{p['id']}.npz"); maxdiff[p["id"]] = float(np.abs(out["m3_tst"] - sv["single_m3_tst"]).max()); gate_same = int(sv["single_gate_passed"]) == out["gate"]
            print(f"  {name} {p['id']}: gate {out['gate']} (same as saved: {gate_same}) max|p3 - saved| = {maxdiff[p['id']]:.2e}  ({time.time() - t1:.0f}s)", flush=True)
        c2 = E.froc_curves(S2, sc2); v2 = tuple(E.froc_stat(c2, None, b) for b in E.BUDGETS)
        res[e] |= {"recomputed": v2, "n_recomputed": len(S2), "max_abs_p_diff": maxdiff}
        print(f"[{name}] (2) recomputed pipeline, n={len(S2)}: " + " / ".join(f"{x:.4f}" for x in v2) + f"   saved-score harness {tuple(round(x, 4) for x in v)}", flush=True)
        bad |= max(abs(x - y) for x, y in zip(v2, v)) > 1e-4
        (OUT / "parity.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "parity.json").write_text(json.dumps(res, indent=1, default=float))
    print("PARITY", "FAILED" if bad else "OK", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
