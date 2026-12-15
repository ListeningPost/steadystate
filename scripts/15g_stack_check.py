#!/usr/bin/env python3
"""EXPLORATORY stack check (requested after Parts 4/5; every piece was already seen on CHB-MIT test, so this is not a confirmation).
Four arms on the common patients: (1) pretrained CBraMod, (2) FA4a CBraMod-LeJEPA alone, (3) FA4a + concat38 ([h_t, h_t - b_5min], G=2), (4) arm 3 + EMG p95 fallback to M0 (threshold = p95 of select-slice background).
60 s re-paged valid FROC at <= 0.25/0.35/0.50, M3 and M3+B4 at tau 0.5, paired subject bootstrap vs arm 1. Zero training.
usage: python scripts/15g_stack_check.py --pre R/cb_scores_s1 --a R/fa4a/scores_s1 --stack R/stack/4a/concat38 --sqi-dir R/sqi --report out.md"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).parent


def lm(n, f):
    s = importlib.util.spec_from_file_location(n, H / f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m  # type: ignore[union-attr]


def main():
    ap = argparse.ArgumentParser()
    for k in ("pre", "a", "stack", "sqi_dir", "report"):
        ap.add_argument("--" + k.replace("_", "-"), type=Path, required=True)
    a = ap.parse_args(); p = lm("p13", "13_dense_persistence.py"); g = lm("g15f", "15f_sqi_gate_eval.py")
    L = {"pre": p.load(a.pre), "a": p.load(a.a), "stack": p.load(a.stack)}
    ids = sorted(set.intersection(*({d["id"] for d in D} for D in L.values())))
    L = {k: [d for d in D if d["id"] in ids] for k, D in L.items()}
    S = g.attach(L["stack"], a.sqi_dir)
    bg = np.concatenate([d["emg_sel"][(d["y_sel"] == 0) & np.isfinite(d["emg_sel"])] for d in S]); thr = {"p95": float(np.percentile(bg, 95)), "p90": float(np.percentile(bg, 90)), "p99": float(np.percentile(bg, 99))}
    arms = {"1 pretrained CBraMod": L["pre"], "2 FA4a LeJEPA alone": L["a"], "3 FA4a + concat38": L["stack"], "4 FA4a + concat38 + EMG p95 fallback": [g.gated(d, "emg_p95", "m0", thr) for d in S]}
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]; allp = np.arange(len(ids)); j5 = int(np.argmin(np.abs(p.TAUS - 0.5)))
    C = {n: p.curves(D, 1, 1) for n, D in arms.items()}; B = {n: p.b4_curve(D, 1, 1) for n, D in arms.items()}; c0, b0 = C["1 pretrained CBraMod"], B["1 pretrained CBraMod"]
    ci = lambda x: np.percentile([x[i].mean() for i in boot], [2.5, 97.5])
    md = [f"## Exploratory stack check ({len(ids)} common CHB-MIT patients; zero training; every component already seen on this test set)", "",
          f"EMG p95 threshold {thr['p95']:.3f} from select-slice background of the stack arm. Fraction of test windows flagged by it: {100 * np.mean(np.concatenate([g.flags(d, 'tst', 'emg_p95', thr) for d in S])):.1f}%.", "",
          "### Valid-FROC sensitivity (M3), difference vs pretrained with paired 95% CI", "", "| arm | <= 0.25 | diff [95% CI] | <= 0.35 | diff [95% CI] | <= 0.50 | diff [95% CI] |", "|---|---|---|---|---|---|---|"]
    for n, c in C.items():
        cells = []
        for b in (0.25, 0.35, 0.50):
            v = p.stat(c, allp, b)
            if n.startswith("1"):
                cells.append(f"{v:.3f} | |")
            else:
                d_ = [x for x in (p.stat(c, i, b) - p.stat(c0, i, b) for i in boot) if np.isfinite(x)]; lo, hi = np.percentile(d_, [2.5, 97.5]); cells.append(f"{v:.3f} | {v - p.stat(c0, allp, b):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        md.append(f"| {n} | " + " ".join(cells))
    md += ["", "### Tau 0.5, paired over patients (diff vs pretrained)", "", "| arm | M3 sens | M3 sens diff [CI] | M3 FA/h | M3 FA/h diff [CI] | M3+B4 sens | diff [CI] | M3+B4 FA/h | diff [CI] | worst-patient FA/h (B4) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in arms:
        row = [n]
        for (cc, c_0) in ((C[n], c0), (B[n], b0)):
            for k in ("sens", "fa"):
                v = cc[k][:, j5]; dd = v - c_0[k][:, j5]; row += [f"{v.mean():.3f}", "" if n.startswith("1") else f"{dd.mean():+.3f} [{ci(dd)[0]:+.3f}, {ci(dd)[1]:+.3f}]"]
        row.append(f"{B[n]['fa'][:, j5].max():.2f}"); md.append("| " + " | ".join(row) + " |")
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
