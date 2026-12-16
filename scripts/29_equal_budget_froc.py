#!/usr/bin/env python3
"""Remediation Tier 1 item 3: the equal-alarm-budget valid FROC next to the default operating point (tau = 0.5), M0 / M1 / M1_bal / M3 / M3 + B4, on CHB-MIT, from the stored 06a / 24a score directories.

Reuses, unchanged: 13_dense_persistence.py (60 s re-paged alarms, valid FROC = best mean sensitivity over the fixed tau grid at mean FA/h <= budget with predicted-positive fraction <= 5%, oracle tau on the test slices for EVERY arm)
and 06b_levers.py's causal alarm-rate watchdog B4 (K = 2, fallback to M0 at tau 0.5 for 60 minutes; for the FROC it is applied at every tau of the grid).
PARITY first: m0 / m1 / m3 of the balanced-probe score directory (24a) must equal the published 06a score directory to float32 tolerance, otherwise nothing is reported.
Intervals: 10,000-resample paired subject bootstrap, seed 42 (patients resampled, every statistic recomputed on each resample).

usage: python scripts/29_equal_budget_froc.py --published <06a dir> --balanced <24a dir> --name "CBraMod" --report out.md [--json out.json]"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

BUDGETS = (0.25, 0.50)
ARMS = (("m0", "M0 population head"), ("m1", "M1 naive probe"), ("m1bal", "M1_bal balanced probe"), ("m3", "M3 certified patch"), ("m3b4", "M3 + B4 watchdog"))


def load_mod(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--published", type=Path, required=True); ap.add_argument("--balanced", type=Path, required=True)
    ap.add_argument("--name", default="encoder"); ap.add_argument("--report", type=Path, required=True); ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    p13 = load_mod("p13", "13_dense_persistence.py"); lev = load_mod("lev06b", "06b_levers.py")
    D = p13.load(a.balanced); R = {d["id"]: d for d in p13.load(a.published)}
    bad = [f"{d['id']} {h} {sl}" for d in D for h in ("m0", "m1", "m3") for sl in ("sel", "tst") if d["id"] not in R or not np.allclose(d[f"single_{h}_{sl}"], R[d["id"]][f"single_{h}_{sl}"], atol=2e-5)]
    if bad or set(R) != {d["id"] for d in D}:
        print("PARITY FAILED", bad[:10]); sys.exit(2)
    print(f"parity OK on {len(D)} patients"); n = len(D); allp = np.arange(n)
    j5 = int(np.argmin(np.abs(p13.TAUS - 0.5)))
    curves, tau5 = {}, {}
    for h in ("m0", "m1", "m1bal", "m3"):
        p13.SCORE = f"single_{h}"; curves[h] = p13.curves(D, 1, 1)
    sens = np.zeros((n, len(p13.TAUS))); fa = np.zeros_like(sens); ppf = np.zeros_like(sens)
    for i, d in enumerate(D):
        fb = d["single_m0_tst"] > 0.5
        for j, tau in enumerate(p13.TAUS):
            pr, _ = lev.watchdog(d["single_m3_tst"] > tau, fb, d["ts_tst"], 2)
            e = p13.ev(d, "tst", pr); sens[i, j], fa[i, j], ppf[i, j] = e.sensitivity, e.fa_per_hour, pr.mean()
    curves["m3b4"] = {"sens": sens, "fa": fa, "ppf": ppf}
    for h, _ in ARMS:
        c = curves[h]; tau5[h] = {"sens": float(c["sens"][:, j5].mean()), "fa_mean": float(c["fa"][:, j5].mean()), "fa_worst": float(c["fa"][:, j5].max()), "worst_patient": D[int(np.argmax(c["fa"][:, j5]))]["id"], "per_patient_sens": {d["id"]: float(c["sens"][i, j5]) for i, d in enumerate(D)}, "per_patient_fa": {d["id"]: float(c["fa"][i, j5]) for i, d in enumerate(D)}}
    n_ev = [int(p13.ev(d, "tst", d["single_m0_tst"] > 0.5).n_events) for d in D]; gate = [int(d["single_gate_passed"]) for d in D]
    from steadystate.events import event_metrics
    for h in ("m0", "m1", "m1bal", "m3"):  # legacy merged-alarm definition, kept for continuity with the earlier tables
        tau5[h]["fa_merged_mean"] = float(np.mean([event_metrics(d["ts_tst"], d["y_tst"], (d[f"single_{h}_tst"] > 0.5).astype(int), window_sec=float(d["window_sec"]), alarm_mode="merged").fa_per_hour for d in D]))
    rng = np.random.default_rng(42); idxs = [rng.integers(0, n, n) for _ in range(10_000)]
    ci = lambda v: tuple(float(x) for x in np.nanpercentile(np.array(v)[np.isfinite(v)], [2.5, 97.5]))  # noqa: E731
    out: dict = {"name": a.name, "patients": [d["id"] for d in D], "test_seizures": dict(zip([d["id"] for d in D], n_ev)), "m3_gate_passed": dict(zip([d["id"] for d in D], gate)), "tau0.5": tau5, "froc": {}, "paired": {}}
    for b in BUDGETS:
        out["froc"][str(b)] = {}
        for h, _ in ARMS:
            pt = p13.stat(curves[h], allp, b); lo, hi = ci([p13.stat(curves[h], i, b) for i in idxs])
            out["froc"][str(b)][h] = {"value": pt, "ci": [lo, hi]}
    for A, B in (("m3", "m0"), ("m1", "m0"), ("m1bal", "m0"), ("m3b4", "m0"), ("m3b4", "m3"), ("m3", "m1")):
        for b in BUDGETS:
            pt = p13.stat(curves[A], allp, b) - p13.stat(curves[B], allp, b)
            lo, hi = ci([p13.stat(curves[A], i, b) - p13.stat(curves[B], i, b) for i in idxs])
            out["paired"][f"{A}-{B}@{b}"] = {"diff": pt, "ci": [lo, hi]}
    md = [f"## {a.name}: default operating point and equal alarm budget ({n} patients, CHB-MIT; parity with the published scores verified)", "",
          "| arm | tau = 0.5 sensitivity | tau = 0.5 mean FA/h | worst-patient FA/h | valid FROC <= 0.25 FA/h (95% CI) | valid FROC <= 0.50 FA/h (95% CI) |", "|---|---:|---:|---:|---|---|"]
    for h, lab in ARMS:
        t = tau5[h]; f = out["froc"]
        cell = lambda b: f"{100 * f[str(b)][h]['value']:.1f}% [{100 * f[str(b)][h]['ci'][0]:.1f}, {100 * f[str(b)][h]['ci'][1]:.1f}]"  # noqa: E731
        md.append(f"| {lab} | {100 * t['sens']:.1f}% | {t['fa_mean']:.2f} | {t['fa_worst']:.2f} ({t['worst_patient']}) | {cell(0.25)} | {cell(0.50)} |")
    md += ["", "Paired differences (pts, subject bootstrap 95% CI, 10,000 resamples, seed 42):", "", "| A - B | valid FROC <= 0.25 | valid FROC <= 0.50 |", "|---|---|---|"]
    for A, B in (("m3", "m0"), ("m1", "m0"), ("m1bal", "m0"), ("m3b4", "m0"), ("m3b4", "m3"), ("m3", "m1")):
        cells = [f"{100 * out['paired'][f'{A}-{B}@{b}']['diff']:+.1f} [{100 * out['paired'][f'{A}-{B}@{b}']['ci'][0]:+.1f}, {100 * out['paired'][f'{A}-{B}@{b}']['ci'][1]:+.1f}]" for b in BUDGETS]
        md.append(f"| {A.upper().replace('M3B4', 'M3+B4')} - {B.upper()} | {cells[0]} | {cells[1]} |")
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
