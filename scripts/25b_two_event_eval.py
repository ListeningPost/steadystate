#!/usr/bin/env python3
"""HN-critique item 2, evaluation: the two-seizure mode (25a) against the published 4-way protocol (06a score dir), pre-registered bar below.

PARITY: on every patient present in both, the 2-event M0 scores restricted to the 4-way test stream (windows after seizure 3 + 60 s) must equal the 4-way M0 scores (M0 does not depend on the split), and the time stamps must match. Otherwise nothing is reported.

Comparisons (alarms re-paged every 60 s, tau = 0.5, B4 = K 2 watchdog with fallback to M0, exactly 06b's code):
  A. like for like: the SAME test windows (after seizure 3) for patients with >= 4 events: 2-event M3 / M3+B4 minus 4-way M3 / M3+B4 (paired subject bootstrap 95% CI, 10,000 resamples, seed 42)
  B. the expanded cohort on each patient's own 2-event test stream (after seizure 2), including the 3-event patients the 4-way protocol could not score
PRE-REGISTERED BAR (written before any number was read): the 2-event mode PASSES if (i) the leakage assertion held (25a), (ii) it makes more patients scorable, (iii) the point difference in M3 event sensitivity on the common stream is within 3.0 points of the 4-way value
(|2-event - 4-way| <= 3.0), and (iv) the point difference in mean M3 + B4 false alarms per hour is <= +0.05 (not inflated). Confidence intervals are reported next to every difference; the bar is on the point estimates, as the plan states it.

usage: python scripts/25b_two_event_eval.py --two-event <25a dir> --four-way <06a dir> --name CBraMod --report out.md"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

from steadystate.events import event_metrics


def load_mod(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def boot(x: np.ndarray, n: int = 10_000, seed: int = 42):
    x = x[np.isfinite(x)]
    means = x[np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def arms(lev, ts, y, w, m0, m3):
    """sens, FA/h for M0, M3 and M3 + B4 on one stream."""
    out = {}
    for name, pred in (("m0", m0 > 0.5), ("m3", m3 > 0.5), ("m3b4", lev.watchdog(m3 > 0.5, m0 > 0.5, ts, 2)[0])):
        e = event_metrics(ts, y, pred.astype(int), window_sec=w, alarm_mode="repaged")
        out[name] = (e.sensitivity, e.fa_per_hour)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--two-event", type=Path, required=True); ap.add_argument("--four-way", type=Path, required=True)
    ap.add_argument("--name", default="encoder"); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    p13 = load_mod("p13", "13_dense_persistence.py"); lev = load_mod("lev06b", "06b_levers.py")
    D2 = {f.stem: dict(np.load(f, allow_pickle=False)) for f in sorted(a.two_event.glob("chb*.npz"))}
    D4 = {d["id"]: d for d in p13.load(a.four_way)}
    both = sorted(set(D2) & set(D4)); missing = sorted(set(D4) - set(D2))
    # ---- parity
    bad = []
    for pid in both:
        d2, d4 = D2[pid], D4[pid]; c = d2["common_tst"].astype(bool)
        if c.sum() != len(d4["ts_tst"]) or not np.allclose(d2["ts_tst"][c], d4["ts_tst"]):
            bad.append(f"{pid}: the common stream differs ({int(c.sum())} vs {len(d4['ts_tst'])} windows)"); continue
        if not np.allclose(d2["single_m0_tst"][c], d4["single_m0_tst"], atol=2e-5):
            bad.append(f"{pid}: M0 differs, max |diff| {np.abs(d2['single_m0_tst'][c] - d4['single_m0_tst']).max():.2e}")
    if bad or missing:
        print("PARITY FAILED\n" + "\n".join(bad[:20]) + (f"\n4-way patients absent from the 2-event run: {missing}" if missing else "")); sys.exit(2)
    print(f"parity OK on {len(both)} common patients (time stamps and M0 on the 4-way test stream)")
    # ---- A. like for like on the common stream
    A = {}
    for pid in both:
        d2, d4 = D2[pid], D4[pid]; c = d2["common_tst"].astype(bool); w = float(d2["window_sec"])
        r2 = arms(lev, d2["ts_tst"][c], d2["y_tst"][c], w, d2["single_m0_tst"][c], d2["single_m3_tst"][c])
        r4 = arms(lev, d4["ts_tst"], d4["y_tst"], w, d4["single_m0_tst"], d4["single_m3_tst"])
        A[pid] = (r2, r4, int(d2["single_gate_passed"]), int(d4["single_gate_passed"]))
    col = lambda i, arm, k: np.array([A[p][i][arm][k] for p in both], float)  # noqa: E731
    md = [f"## {a.name}: two-seizure mode vs the 4-way protocol (parity verified on {len(both)} common patients)", "",
          f"Eligible patients: 4-way {len(D4)}, two-event {len(D2)} (**+{len(set(D2) - set(D4))}**: {', '.join(sorted(set(D2) - set(D4))) or 'none'}).", "",
          "### A. Like for like: the same test windows (after seizure 3), common patients", "",
          "| arm | event sensitivity 4-way | event sensitivity 2-event | FA/h 4-way | FA/h 2-event |", "|---|---:|---:|---:|---:|"]
    for arm, lab in (("m0", "M0 population head"), ("m3", "M3 certified patch"), ("m3b4", "M3 + B4 watchdog")):
        md.append(f"| {lab} | {np.nanmean(col(1, arm, 0)):.3f} | {np.nanmean(col(0, arm, 0)):.3f} | {col(1, arm, 1).mean():.2f} | {col(0, arm, 1).mean():.2f} |")
    g2, g4 = sum(A[p][2] for p in both), sum(A[p][3] for p in both)
    md += ["", f"Gate pass: 4-way {g4}/{len(both)}, 2-event {g2}/{len(both)}.", "", "| 2-event minus 4-way | paired difference (95% CI) |", "|---|---|"]
    res = {}
    for arm, lab in (("m3", "M3 event sensitivity (pts)"), ("m3b4", "M3 + B4 event sensitivity (pts)")):
        m, lo, hi = boot(100 * (col(0, arm, 0) - col(1, arm, 0))); res[arm + "s"] = m; md.append(f"| {lab} | {m:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    for arm, lab in (("m3", "M3 FA/h"), ("m3b4", "M3 + B4 FA/h")):
        m, lo, hi = boot(col(0, arm, 1) - col(1, arm, 1)); res[arm + "f"] = m; md.append(f"| {lab} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    # ---- B. expanded cohort, own stream
    ids = sorted(D2)
    B = {pid: arms(lev, D2[pid]["ts_tst"], D2[pid]["y_tst"], float(D2[pid]["window_sec"]), D2[pid]["single_m0_tst"], D2[pid]["single_m3_tst"]) for pid in ids}
    md += ["", f"### B. Expanded cohort ({len(ids)} patients) on each patient's own 2-event test stream (after seizure 2)", "", "| arm | event sensitivity | mean FA/h | worst-patient FA/h |", "|---|---:|---:|---:|"]
    for arm, lab in (("m0", "M0 population head"), ("m3", "M3 certified patch"), ("m3b4", "M3 + B4 watchdog")):
        s = np.array([B[p][arm][0] for p in ids], float); f = np.array([B[p][arm][1] for p in ids], float)
        md.append(f"| {lab} | {np.nanmean(s):.3f} | {f.mean():.2f} | {f.max():.2f} |")
    gate_all = sum(int(D2[p]["single_gate_passed"]) for p in ids)
    md += ["", f"Gate pass on the expanded cohort: {gate_all}/{len(ids)}.", "", "| patient | events | fold | frozen (beta, l2, anchor) | gate | M0 sens | M3 sens | M3+B4 sens | M3+B4 FA/h | new vs 4-way |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for p in ids:
        d = D2[p]; cfg = tuple(float(x) for x in d["cfg"])
        md.append(f"| {p} | {int(d['n_events'])} | {int(d['fold'])} | {cfg} | {int(d['single_gate_passed'])} | {B[p]['m0'][0]:.2f} | {B[p]['m3'][0]:.2f} | {B[p]['m3b4'][0]:.2f} | {B[p]['m3b4'][1]:.2f} | {'yes' if p not in D4 else ''} |")
    # ---- bar
    more = len(set(D2) - set(D4)) > 0
    bar_s = abs(res["m3s"]) <= 3.0; bar_f = res["m3b4f"] <= 0.05
    md += ["", "### Pre-registered bar", "", f"- (ii) more patients scorable: **{'PASS' if more else 'FAIL'}** (+{len(set(D2) - set(D4))})",
           f"- (iii) |M3 sensitivity difference| <= 3.0 pts on the common stream: **{'PASS' if bar_s else 'FAIL'}** ({res['m3s']:+.1f})",
           f"- (iv) M3 + B4 FA/h difference <= +0.05: **{'PASS' if bar_f else 'FAIL'}** ({res['m3b4f']:+.2f})", "- (i) zero leakage: asserted inside 25a for every fold (the run aborts otherwise); see its log."]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
