#!/usr/bin/env python3
"""Compare the three arms (locked baseline, #1 Seq-Only, #1 + #2a Seq + Artifact) on the same 18 patients, the same splits, the 60 s re-paged alarm metric, tau 0.5, no persistence, no tuning on test.
For every arm: M0, M1, M3 and M3 + B4 watchdog (K=2, fallback = M0 at tau 0.5); paired 95% CIs (patients resampled); valid FROC (predicted-positive fraction <= 5%) at mean FA/h <= 0.10 / 0.25 / 0.50;
and the pre-registered Go gate for #2b (>= 80% event sensitivity at mean FA/h <= 0.25, or M3+B4 mean FA/h <= 0.28 while holding >= 75% sensitivity, i.e. at least 2x below the locked 0.58)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_levers():
    spec = importlib.util.spec_from_file_location("lv", Path(__file__).with_name("06b_levers.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["lv"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=scores_dir (first one is the locked baseline)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lv = load_levers()
    arms = {}
    for spec in a.arm:
        name, d = spec.split("=")
        arms[name] = [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(Path(d).glob("chb*.npz"))]
    ids = [[d["id"] for d in v] for v in arms.values()]
    assert all(i == ids[0] for i in ids), "arms must cover the same patients"
    n = len(ids[0]); HEADS = ("m0", "m1", "m3")
    md = [f"# Stage 1: causal 64 s sequence head (+ artifact features), CHB-MIT universal-brain, {n} patients\n", "tau 0.5, no persistence, re-paged 60 s alarms, M3+B4 = watchdog K=2 with fallback M0 at tau 0.5. All selection happened on reference patients / select slices; the test slices are read once, here.\n"]
    res, ext = {}, {}
    for name, D in arms.items():
        r = {h: [] for h in HEADS}; rb = []
        for d in D:
            preds = {h: lv.postproc(d[f"single_{h}_tst"], d["ts_tst"], "none", 0.5) for h in HEADS}
            for h in HEADS:
                m = lv.ev(d, "tst", preds[h]); r[h].append((m.sensitivity, m.fa_per_hour))
            p, _ = lv.watchdog(preds["m3"], preds["m0"], d["ts_tst"], 2); m = lv.ev(d, "tst", p); rb.append((m.sensitivity, m.fa_per_hour))
        res[name] = {h: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for h, v in r.items()} | {"m3b4": (np.array([x[0] for x in rb]), np.array([x[1] for x in rb]))}
    md.append("## Operating point tau 0.5: event sensitivity / FA/h mean / FA/h max (worst patient)\n\n| arm | M0 | M1 | M3 | M3 + B4 (K=2) | gate pass |\n|---|---|---|---|---|---|")
    for name, D in arms.items():
        cell = lambda k: f"{res[name][k][0].mean():.3f} / {res[name][k][1].mean():.2f} / {res[name][k][1].max():.2f} ({D[int(np.argmax(res[name][k][1]))]['id']})"
        md.append(f"| {name} | {cell('m0')} | {cell('m1')} | {cell('m3')} | {cell('m3b4')} | {np.mean([int(d['single_gate_passed']) for d in D]):.0%} |")
    names = list(arms)
    md.append("\n## Paired 95% CIs (patients resampled): sensitivity / FA mean / FA max\n\n| comparison | level | sensitivity | FA mean | FA max |\n|---|---|---|---|---|")
    def row(label, A, B, kA, kB, lvl):
        b = lv.boot(res[A][kA][0], res[B][kB][0], res[A][kA][1], res[B][kB][1])
        md.append(f"| {label} | {lvl} | {lv.fmt(b['sens'])} | {lv.fmt(b['fa_mean'])} | {lv.fmt(b['fa_max'])} |")
    base = names[0]
    for A in names[1:]:
        row(f"{A} M3 - {base} M3", A, base, "m3", "m3", "M3"); row(f"{A} M3+B4 - {base} M3+B4", A, base, "m3b4", "m3b4", "M3+B4")
        row(f"{A} M3 - {A} M0", A, A, "m3", "m0", "M3"); row(f"{A} M3 - {A} M1", A, A, "m3", "m1", "M3")
        row(f"{A} M3+B4 - {A} M0", A, A, "m3b4", "m0", "M3+B4"); row(f"{A} M3+B4 - {A} M1", A, A, "m3b4", "m1", "M3+B4")
    if len(names) > 2:
        row(f"{names[2]} M3 - {names[1]} M3", names[2], names[1], "m3", "m3", "M3"); row(f"{names[2]} M3+B4 - {names[1]} M3+B4", names[2], names[1], "m3b4", "m3b4", "M3+B4")
    # FROC (valid points only), M0 / M1 / M3 and M3 + B4(K=2)
    md.append("\n## Valid FROC (predicted-positive fraction <= 5%): best mean event sensitivity at mean FA/h <= target (its FA mean / FA max)\n\n| arm | head | <= 0.10 | <= 0.25 | <= 0.50 |\n|---|---|---|---|---|")
    best_any = {}
    for name, D in arms.items():
        curves = {h: [] for h in HEADS + ("m3b4",)}
        for tau in lv.TAUS:
            per = {h: [] for h in curves}
            frac = {h: [] for h in HEADS}
            for d in D:
                pr = {h: lv.postproc(d[f"single_{h}_tst"], d["ts_tst"], "none", tau) for h in HEADS}
                for h in HEADS:
                    m = lv.ev(d, "tst", pr[h]); per[h].append((m.sensitivity, m.fa_per_hour)); frac[h].append(pr[h].mean())
                fb = lv.postproc(d["single_m0_tst"], d["ts_tst"], "none", 0.5)
                p, _ = lv.watchdog(pr["m3"], fb, d["ts_tst"], 2); m = lv.ev(d, "tst", p); per["m3b4"].append((m.sensitivity, m.fa_per_hour))
            for h in curves:
                ok = (np.mean(frac["m3" if h == "m3b4" else h]) <= 0.05)
                if ok:
                    curves[h].append((float(np.mean([x[0] for x in per[h]])), float(np.mean([x[1] for x in per[h]])), float(np.max([x[1] for x in per[h]]))))
        for h, label in (("m0", "M0"), ("m1", "M1"), ("m3", "M3"), ("m3b4", "M3 + B4")):
            def best(t):
                c = [x for x in curves[h] if x[1] <= t]
                if not c:
                    return "none"
                b = max(c, key=lambda x: x[0]); return f"{b[0]:.3f} ({b[1]:.2f} / {b[2]:.1f})"
            md.append(f"| {name} | {label} | {best(0.10)} | {best(0.25)} | {best(0.50)} |")
            c25 = [x for x in curves[h] if x[1] <= 0.25]
            best_any[(name, h)] = max((x[0] for x in c25), default=float("nan"))
    # Go gate
    gate = []
    for name in names:
        s_ok = best_any[(name, "m3")] >= 0.80 or best_any[(name, "m3b4")] >= 0.80
        k = res[name]["m3b4"]; d_ok = k[1].mean() <= 0.28 and k[0].mean() >= 0.75
        gate.append(f"- **{name}**: >= 80% sensitivity at mean FA/h <= 0.25 on the valid FROC: {'YES' if s_ok else 'no'} (best M3 {best_any[(name, 'm3')]:.3f}, best M3+B4 {best_any[(name, 'm3b4')]:.3f}); M3+B4 at tau 0.5 FA/h <= 0.28 with >= 75% sensitivity: {'YES' if d_ok else 'no'} ({k[0].mean():.3f} / {k[1].mean():.2f})")
    md.append("\n## Go gate for #2b (dense stride + CBraMod)\n\n" + "\n".join(gate))
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
