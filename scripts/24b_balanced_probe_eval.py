#!/usr/bin/env python3
"""HN-critique ablation 1, CHB-MIT evaluation: M1_bal against M1 and the certified patch M3, on the locked splits, with the locked metrics.

Reads the score directory written by 24a_balanced_probe_scores.py. Reuses 13_dense_persistence.py's curve code unchanged (60 s re-paged alarms, valid FROC = best mean sensitivity at mean FA/h <= budget with predicted-positive fraction <= 5%), pointing its SCORE at each arm.

1. PARITY: m0 / m1 / m3 in the new scores must equal the published 06a scores (--reference-dir) to float32 tolerance; otherwise the new arms are not on the same footing and nothing below is reported.
2. Per arm: at tau = 0.5 mean event sensitivity, mean and worst FA/h (re-paged), window macro-F1; and the valid FROC at <= 0.25 / 0.50 FA/h.
3. Paired differences (common patients, 10,000-resample subject bootstrap 95% CI, seed 42): M3 - M1bal, M3 - M1rbal, M1bal - M1.

usage: python scripts/24b_balanced_probe_eval.py --scores <dir> --reference-dir <06a dir> --name "CBraMod" --report out.md"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ARMS = (("m0", "M0 population head"), ("m1", "M1 naive probe (published)"), ("m1s", "M1s unweighted standalone"), ("m1bal", "M1_bal balanced standalone"), ("m1rbal", "M1r_bal balanced residual on M0"), ("m3", "M3 certified patch"))
BUDGETS = (0.25, 0.50)


def load_mod(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def boot(deltas: np.ndarray, n: int = 10_000, seed: int = 42) -> tuple[float, float, float]:
    d = deltas[np.isfinite(deltas)]
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    f = []
    for c in (0, 1):
        tp, fp, fn = int(((y == c) & (pred == c)).sum()), int(((y != c) & (pred == c)).sum()), int(((y == c) & (pred != c)).sum())
        f.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True); ap.add_argument("--reference-dir", type=Path, required=True)
    ap.add_argument("--name", default="encoder"); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    p13 = load_mod("p13", "13_dense_persistence.py")
    D = p13.load(a.scores); R = {d["id"]: d for d in p13.load(a.reference_dir)}
    ids = [d["id"] for d in D]
    # ---- 1. parity
    bad = []
    for d in D:
        r = R.get(d["id"])
        if r is None:
            bad.append(f"{d['id']}: absent from reference"); continue
        for h in ("m0", "m1", "m3"):
            for sl in ("sel", "tst"):
                if not np.allclose(d[f"single_{h}_{sl}"], r[f"single_{h}_{sl}"], atol=2e-5):
                    bad.append(f"{d['id']} {h} {sl}: max |diff| {np.abs(d[f'single_{h}_{sl}'] - r[f'single_{h}_{sl}']).max():.2e}")
    only_ref = sorted(set(R) - set(ids))
    if bad or only_ref:
        print("PARITY FAILED\n" + "\n".join(bad[:20]) + (f"\nin reference only: {only_ref}" if only_ref else "")); sys.exit(2)
    print(f"parity OK on {len(ids)} patients (m0, m1, m3, sel and tst slices)")
    # ---- 2. per arm, per patient
    tab = {}
    for h, _ in ARMS:
        p13.SCORE = f"single_{h}"
        c = p13.curves(D, 1, 1)
        sens = np.array([p13.ev(d, "tst", d[f"single_{h}_tst"] > 0.5).sensitivity for d in D])
        fa = np.array([p13.ev(d, "tst", d[f"single_{h}_tst"] > 0.5).fa_per_hour for d in D])
        mf = np.array([macro_f1(d["y_tst"], (d[f"single_{h}_tst"] > 0.5).astype(int)) for d in D])
        tab[h] = {"sens": sens, "fa": fa, "f1": mf, "c": c, "froc": {b: p13.stat(c, np.arange(len(D)), b) for b in BUDGETS}}
    gate = np.array([int(d["single_gate_passed"]) for d in D])
    n_ev = np.array([p13.ev(D[i], "tst", D[i]["single_m0_tst"] > 0.5).n_events for i in range(len(D))])
    md = [f"## {a.name}: balanced-probe ablation on CHB-MIT ({len(D)} patients, {int(n_ev.sum())} test seizures, parity with published scores verified)", "",
          "| arm | event sensitivity | mean FA/h | worst-patient FA/h | window macro-F1 | valid FROC <= 0.25 FA/h | valid FROC <= 0.50 FA/h |", "|---|---:|---:|---:|---:|---:|---:|"]
    for h, label in ARMS:
        t = tab[h]
        md.append(f"| {label} | {np.nanmean(t['sens']):.3f} | {t['fa'].mean():.2f} | {t['fa'].max():.2f} | {t['f1'].mean():.3f} | {t['froc'][0.25]:.3f} | {t['froc'][0.50]:.3f} |")
    md += ["", f"M3 gate passed on {int(gate.sum())}/{len(gate)} patients. M1 / M1s / M1_bal / M1r_bal have no gate. Operating point: tau = 0.5 (argmax), alarms re-paged every 60 s; valid FROC over the locked tau grid, predicted-positive fraction <= 5%.", "",
           "### Paired differences (arm A minus arm B, subject bootstrap 95% CI)", "", "| A - B | event sensitivity (pts) | FA/h at tau 0.5 | window macro-F1 | valid FROC <= 0.25 (pts) | valid FROC <= 0.50 (pts) |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(42); idxs = [rng.integers(0, len(D), len(D)) for _ in range(10_000)]
    for A, B in (("m3", "m1bal"), ("m3", "m1rbal"), ("m1bal", "m1"), ("m1rbal", "m1"), ("m3", "m1")):
        cells = []
        for key, scale in (("sens", 100), ("fa", 1), ("f1", 1)):
            m, lo, hi = boot((tab[A][key] - tab[B][key]) * scale); cells.append(f"{m:+.{1 if scale == 100 else 2 if key == 'fa' else 3}f} [{lo:+.{1 if scale == 100 else 2 if key == 'fa' else 3}f}, {hi:+.{1 if scale == 100 else 2 if key == 'fa' else 3}f}]")
        for b in BUDGETS:
            allp = np.arange(len(D)); pt = p13.stat(tab[A]["c"], allp, b) - p13.stat(tab[B]["c"], allp, b)
            d = np.array([p13.stat(tab[A]["c"], i, b) - p13.stat(tab[B]["c"], i, b) for i in idxs]); d = d[np.isfinite(d)]
            lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
            cells.append(f"{100 * pt:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        md.append(f"| {A.upper()} - {B.upper()} | " + " | ".join(cells) + " |")
    md += ["", "### Per patient (event sensitivity at tau 0.5, test seizures in brackets)", "", "| patient | seizures | " + " | ".join(h.upper() for h, _ in ARMS) + " | M3 gate |", "|---|---:|" + "---:|" * len(ARMS) + "---:|"]
    for i, d in enumerate(D):
        md.append(f"| {d['id']} | {n_ev[i]} | " + " | ".join(f"{tab[h]['sens'][i]:.2f}" for h, _ in ARMS) + f" | {gate[i]} |")
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
