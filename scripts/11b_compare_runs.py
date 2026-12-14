#!/usr/bin/env python3
"""Paired subject-level comparison of benchmark runs (02 per_subject.csv) and of B4-watchdog scores (06a): fused vs each single encoder, 10,000 bootstrap resamples, 95% CI of (A - B) over the subjects both runs contain.
CHB-MIT: M3 event sensitivity and FA/h at tau 0.5 (60 s re-paged alarms come from 06a/06b; per_subject.csv carries the original merged definition and is labelled so). Sleep-EDF: M3 macro-F1, accuracy, N1 recall."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np


def ci(a, b, n=10000, seed=7):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    if not len(a):
        return "n/a"
    idx = np.random.default_rng(seed).integers(0, len(a), (n, len(a))); d = (a[idx] - b[idx]).mean(1)
    return f"{(a - b).mean():+.3f} [{np.quantile(d, 0.025):+.3f}, {np.quantile(d, 0.975):+.3f}] (n={len(a)})"


def per_subject(path: Path):
    return {r["subject_id"]: r for r in csv.DictReader(path.open())}


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return float("nan")


def compare_csv(runs: dict[str, Path], keys: list[tuple[str, str]], title: str, md: list[str], ref: str):
    R = {n: per_subject(p) for n, p in runs.items()}
    md.append(f"### {title}\n\n| run | " + " | ".join(label for label, _ in keys) + " |\n|---|" + "---|" * len(keys))
    for n, r in R.items():
        md.append(f"| {n} | " + " | ".join(f"{np.nanmean([f(v, k) for v in r.values()]):.3f}" for _, k in keys) + " |")
    md.append(f"\nPaired subject bootstrap 95% CI, {ref} minus the others:\n\n| comparator | " + " | ".join("d " + label for label, _ in keys) + " |\n|---|" + "---|" * len(keys))
    for n in R:
        if n == ref:
            continue
        common = sorted(set(R[ref]) & set(R[n]))
        md.append(f"| {n} | " + " | ".join(ci([f(R[ref][s], k) for s in common], [f(R[n][s], k) for s in common]) for _, k in keys) + " |")
    md.append("")


def compare_scores(dirs: dict[str, Path], md: list[str], ref: str, lv):
    D = {n: {p.stem: dict(np.load(p, allow_pickle=False)) for p in sorted(d.glob("chb*.npz"))} for n, d in dirs.items()}
    res = {}
    for n, d in D.items():
        for sid, z in d.items():
            m3 = z["single_m3_tst"] > 0.5; m0 = z["single_m0_tst"] > 0.5
            wd, _ = lv.watchdog(m3, m0, z["ts_tst"], 2)
            e, w = lv.ev(z, "tst", m3), lv.ev(z, "tst", wd)
            res.setdefault(n, {})[sid] = (e.sensitivity, e.fa_per_hour, w.sensitivity, w.fa_per_hour)
    md.append("### CHB-MIT, 60 s re-paged alarms, tau 0.5 (06a scores, full reference)\n\n| run | M3 sens | M3 FA/h mean | M3 FA/h max | M3 + B4 sens | + B4 FA/h mean | + B4 FA/h max |\n|---|---|---|---|---|---|---|")
    for n, r in res.items():
        v = np.array(list(r.values())); md.append(f"| {n} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.2f} | {v[:, 1].max():.2f} | {v[:, 2].mean():.3f} | {v[:, 3].mean():.2f} | {v[:, 3].max():.2f} |")
    md.append(f"\nPaired subject bootstrap 95% CI, {ref} minus the others:\n\n| comparator | d M3 sens | d M3 FA/h | d (M3+B4) sens | d (M3+B4) FA/h |\n|---|---|---|---|---|")
    for n in res:
        if n == ref:
            continue
        common = sorted(set(res[ref]) & set(res[n]))
        md.append(f"| {n} | " + " | ".join(ci([res[ref][s][j] for s in common], [res[n][s][j] for s in common]) for j in range(4)) + " |")
    md.append("")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chb-scores", nargs="*", default=[], help="name=dir of 06a score folders; the first is the reference (fused)")
    ap.add_argument("--sleep", nargs="*", default=[], help="name=per_subject.csv; first is the reference"); ap.add_argument("--title", default="Sleep-EDF")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(); md = ["# Encoder comparison\n"]
    if a.chb_scores:
        spec = importlib.util.spec_from_file_location("lv", Path(__file__).with_name("06b_levers.py")); lv = importlib.util.module_from_spec(spec); sys.modules["lv"] = lv; spec.loader.exec_module(lv); lv.ALARM_MODE = "repaged"
        pairs = [x.split("=", 1) for x in a.chb_scores]; compare_scores({n: Path(p) for n, p in pairs}, md, pairs[0][0], lv)
    if a.sleep:
        pairs = [x.split("=", 1) for x in a.sleep]
        compare_csv({n: Path(p) for n, p in pairs}, [("M3 macro-F1", "m3_macro_f1"), ("M3 accuracy", "m3_acc"), ("M3 N1 recall", "m3_crit_recall"), ("M0 macro-F1", "m0_macro_f1")], a.title, md, pairs[0][0])
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
