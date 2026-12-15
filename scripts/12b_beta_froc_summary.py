#!/usr/bin/env python3
"""Summarize the class_balance_beta sweep (06a --beta b, then 06b): valid-FROC sensitivity at fixed false-alarm budgets, and per-patient AUROC of the test streams.

Valid FROC = operating points whose predicted-positive fraction is <= 5% (06b's rule). "selected" is the locked baseline (global beta 0.5, patch beta picked on the select slice).
AUROC is computed per patient on the test stream (patients with at least one positive and one negative window); the paired difference is against the fixed beta 0.5 run, patients resampled (10,000)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

BUDGETS = (0.25, 0.5)


def best_at(rows, head: str, budget: float) -> tuple[float, float]:
    c = [r for r in rows if r["config"] == "baseline" and r["head"] == head and float(r["predicted_positive_fraction_mean"]) <= 0.05 and float(r["fa_per_hour_mean"]) <= budget]
    if not c:
        return float("nan"), float("nan")
    b = max(c, key=lambda r: float(r["event_sensitivity_mean"]))
    return float(b["event_sensitivity_mean"]), float(b["fa_per_hour_mean"])


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def per_patient_auc(d: Path, head: str) -> dict[str, float]:
    out = {}
    for f in sorted(d.glob("chb*.npz")):
        z = np.load(f)
        a = auroc(z[f"single_{head}_tst"].astype(np.float64), z["y_tst"].astype(int))
        if np.isfinite(a):
            out[f.stem] = a
    return out


def _dp():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dp13", Path(__file__).with_name("13_dense_persistence.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def stat_worst(c, idx, budget=0.25, worst=1.5):
    s_, f_, p_ = (c[k][idx].mean(0) for k in ("sens", "fa", "ppf")); mx = c["fa"][idx].max(0)
    ok = (p_ <= 0.05) & (f_ <= budget) & (mx <= worst)
    return float(s_[ok].max()) if ok.any() else float("nan")


def paired_froc(a, enc_dirs: dict[str, Path], baseline: Path, md: list[str], name: str) -> None:
    dp = _dp(); base = dp.load(baseline); ids = [d["id"] for d in base]
    cb = dp.curves(base, 1, 1); rng = np.random.default_rng(1); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]; allidx = np.arange(len(ids))
    md += ["", f"### {name}: valid FROC with paired 95% CIs vs the locked baseline M3 (patients resampled, 10,000)", "", "| setting | sens at FA<=0.25 | diff vs baseline | sens at FA<=0.50 | diff vs baseline | sens at mean FA<=0.25 and worst patient <=1.5 |", "|---|---|---|---|---|---|"]
    md.append(f"| selected (locked baseline) | {dp.stat(cb, allidx, 0.25):.3f} | | {dp.stat(cb, allidx, 0.5):.3f} | | {stat_worst(cb, allidx):.3f} |")
    for label, d in enc_dirs.items():
        D = [x for x in dp.load(d) if x["id"] in ids]; c = dp.curves(D, 1, 1); cells = []
        for bud in (0.25, 0.5):
            diff = np.array([dp.stat(c, i, bud) - dp.stat(cb, i, bud) for i in boot]); lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            cells += [f"{dp.stat(c, allidx, bud):.3f}", f"{dp.stat(c, allidx, bud) - dp.stat(cb, allidx, bud):+.3f} [{lo:+.3f}, {hi:+.3f}]"]
        md.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {stat_worst(c, allidx):.3f} |")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--beta-dir", type=Path, required=True); ap.add_argument("--eng-dir", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    md = ["# class_balance_beta sweep (valid FROC, CHB-MIT, test streams)", "",
          "Sensitivity is the best event sensitivity among valid operating points with mean FA/h at or below the budget (oracle-tuned on the test streams, so an upper bound for any threshold choice). AUROC is the mean per-patient window-level AUROC.", ""]
    for enc, name, sel in (("cb", "CBraMod", "levers_cb_s1"), ("lb", "LaBraM", "levers_lb_s1"), ("ub", "universal-brain-base", "levers_ub_s1")):
        md += [f"## {name}", "", "| setting | head | sens at FA<=0.25 (FA) | sens at FA<=0.50 (FA) | mean AUROC (n) | AUROC vs beta 0.5 (paired 95% CI) |", "|---|---|---|---|---|---|"]
        runs = [("selected (locked baseline)", a.eng_dir / f"{sel}.froc.csv", None)] + [(f"beta {b}", a.beta_dir / f"levers_{enc}_b{b.replace(".", "p")}.froc.csv", a.beta_dir / f"{enc}_b{b}") for b in ("0", "0.25", "0.5")]
        ref_auc = {h: per_patient_auc(a.beta_dir / f"{enc}_b0.5", h) for h in ("m0", "m3")}
        for label, froc, sdir in runs:
            if not froc.exists():
                md.append(f"| {label} | | not run | | | |"); continue
            rows = list(csv.DictReader(open(froc)))
            for head in ("m0", "m3"):
                cells = []
                for bud in BUDGETS:
                    s, fa = best_at(rows, head, bud); cells.append(f"{s:.3f} ({fa:.2f})")
                if sdir is not None and sdir.exists():
                    au = per_patient_auc(sdir, head); mean = f"{np.mean(list(au.values())):.3f} ({len(au)})"
                    com = sorted(set(au) & set(ref_auc[head]))
                    d = np.array([au[p] - ref_auc[head][p] for p in com])
                    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)] if len(d) else [float("nan")]
                    ci = f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
                else:
                    mean, ci = "", ""
                md.append(f"| {label} | {head.upper()} | {cells[0]} | {cells[1]} | {mean} | {ci} |")
        paired_froc(a, {f"beta {b}": a.beta_dir / f"{enc}_b{b}" for b in ("0", "0.25", "0.5")}, a.eng_dir / sel.replace("levers_", "").replace("_s1", "_scores_s1"), md, name)
        md.append("")
    a.report.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
