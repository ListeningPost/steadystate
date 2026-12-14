#!/usr/bin/env python3
"""Track A3 stage 2: select (k, alpha) on SELECT slices only, then compare the chosen Procrustes alignment with raw M0 and per-subject unlabeled z-score / CORAL on test windows. Paired subject bootstrap, 10,000 resamples.
CHB-MIT: frozen-M0 event sensitivity / FA/h at tau 0.5 (60 s re-paged alarms), AUROC; 18 benchmark patients, the 6 with < 4 seizures (first 25% of the stream = unlabeled prefix), and all 24. Worst-case FA/h reported.
Sleep-EDF: frozen-M0 accuracy, macro-F1 and N1 recall on night 2 after a 5 / 30 minute unlabeled night-1 prefix (75 subjects). Selection: mean per-subject select-slice AUROC (CHB-MIT) / macro-F1 (Sleep-EDF)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


lv = _load("lv", "06b_levers.py"); lv.ALARM_MODE = "repaged"
PROC = [f"proc{k}A{a}" for k in (16, 32, 64) for a in (0.5, 1.0)]; METHODS = ["raw", "zscore", "coral"] + PROC


def load(dirp):
    return [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(dirp.glob("*.npz"))]


def auroc(s, pos):
    pos = pos.astype(bool); n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro_f1(y, p, n):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1) if (tp + fn) > 0 else np.nan)
    return float(np.nanmean(f))


def boot_ci(a, b, n=10000, seed=7):
    a, b = np.asarray(a, float), np.asarray(b, float); ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    if len(a) == 0:
        return "n/a"
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (n, len(a))); dist = (a[idx] - b[idx]).mean(1)
    return f"{(a - b).mean():+.3f} [{np.quantile(dist, 0.025):+.3f}, {np.quantile(dist, 0.975):+.3f}] (n={len(a)})"


def chb(D, md, J):
    def metrics(d, m):
        y, ts = d["y_tst"].astype(int), d["ts_tst"]
        e = lv.ev(d, "tst", d[f"{m}_tst"] > 0.5)
        return e.sensitivity, e.fa_per_hour, auroc(d[f"{m}_tst"], y == 1)
    split = [d for d in D if int(d["split_ok"])]; unsplit = [d for d in D if not int(d["split_ok"])]
    sel = {m: np.nanmean([auroc(d[f"{m}_sel"], d["y_sel"] == 1) for d in split]) for m in METHODS}
    chosen = max(PROC, key=lambda m: sel[m]); J["chb_chosen"] = chosen
    md.append("### CHB-MIT (frozen M0, no labels of the target used to adapt)\n\n**Selection, mean per-patient select-slice AUROC (18 patients):** " + ", ".join(f"{m} {sel[m]:.3f}" for m in METHODS) + f"\n\nChosen Procrustes config (select only): **{chosen}**\n")
    for title, grp in (("18 benchmark patients", split), ("6 patients with < 4 seizures (0-shot)", unsplit), ("all 24", D)):
        R = {m: np.array([metrics(d, m) for d in grp]) for m in METHODS}
        md.append(f"**{title}** ({', '.join(d['id'] for d in grp) if len(grp) < 8 else str(len(grp)) + ' patients'}); event sens / FA/h mean / FA/h max (patient) / AUROC, tau 0.5:\n\n| method | event sens | FA/h mean | FA/h max (patient) | AUROC |\n|---|---|---|---|---|")
        for m in ["raw", "zscore", "coral", chosen] + [x for x in PROC if x != chosen]:
            r = R[m]; md.append(f"| {m}{' (chosen)' if m == chosen else ''} | {np.nanmean(r[:, 0]):.3f} | {np.nanmean(r[:, 1]):.2f} | {np.nanmax(r[:, 1]):.2f} ({grp[int(np.nanargmax(r[:, 1]))]['id']}) | {np.nanmean(r[:, 2]):.3f} |")
        md.append(f"\nPaired subject bootstrap 95% CI, {chosen} minus comparator:\n\n| comparator | d event sens | d FA/h mean | d AUROC |\n|---|---|---|---|")
        for c in ("raw", "zscore", "coral"):
            md.append(f"| {c} | {boot_ci(R[chosen][:, 0], R[c][:, 0])} | {boot_ci(R[chosen][:, 1], R[c][:, 1])} | {boot_ci(R[chosen][:, 2], R[c][:, 2])} |")
        md.append("")


def sleep(D, md, J, name):
    n = 5
    def met(d, m):
        p = np.argmax(d[f"{m}_tst"], 1); y = d["y_tst"].astype(int); n1 = (y == 1).sum()
        return float((p == y).mean()), macro_f1(y, p, n), float(((p == 1) & (y == 1)).sum() / n1) if n1 else np.nan
    sel = {m: np.nanmean([macro_f1(d["y_sel"].astype(int), np.argmax(d[f"{m}_sel"], 1), n) for d in D if len(d["y_sel"])]) for m in METHODS}
    chosen = max(PROC, key=lambda m: sel[m]); J[f"sleep{name}_chosen"] = chosen
    R = {m: np.array([met(d, m) for d in D]) for m in METHODS}
    md.append(f"### Sleep-EDF, {name} min unlabeled night-1 prefix -> night 2 ({len(D)} subjects, frozen M0)\n\nSelection (mean select-slice macro-F1): " + ", ".join(f"{m} {sel[m]:.3f}" for m in METHODS) + f"\n\nChosen: **{chosen}**\n\n| method | accuracy | macro-F1 | N1 recall |\n|---|---|---|---|")
    for m in ["raw", "zscore", "coral", chosen] + [x for x in PROC if x != chosen]:
        r = R[m]; md.append(f"| {m}{' (chosen)' if m == chosen else ''} | {np.nanmean(r[:, 0]):.3f} | {np.nanmean(r[:, 1]):.3f} | {np.nanmean(r[:, 2]):.3f} |")
    md.append(f"\nPaired subject bootstrap 95% CI, {chosen} minus comparator:\n\n| comparator | d accuracy | d macro-F1 | d N1 recall |\n|---|---|---|---|")
    for c in ("raw", "zscore", "coral"):
        md.append(f"| {c} | {boot_ci(R[chosen][:, 0], R[c][:, 0])} | {boot_ci(R[chosen][:, 1], R[c][:, 1])} | {boot_ci(R[chosen][:, 2], R[c][:, 2])} |")
    md.append("")


def ladder(dirs, md):
    md.append("### Few-shot: M2 -> M3 ladder on aligned features (CHB-MIT, 18 patients, tau 0.5, 60 s re-paged)\n\n| features | event sens | FA/h mean | FA/h max (patient) | gates passed |\n|---|---|---|---|---|")
    R = {}
    for name, p in dirs.items():
        D = load(p)
        rows = np.array([[lv.ev(d, "tst", d["m3_tst"] > 0.5).sensitivity, lv.ev(d, "tst", d["m3_tst"] > 0.5).fa_per_hour] for d in D]); R[name] = rows
        md.append(f"| {name} | {rows[:, 0].mean():.3f} | {rows[:, 1].mean():.2f} | {rows[:, 1].max():.2f} ({D[int(rows[:, 1].argmax())]['id']}) | {sum(int(d['gate']) for d in D)}/{len(D)} |")
    keys = list(R)
    if len(keys) > 1:
        md.append("\nPaired subject bootstrap 95% CI (first minus others is not used; each row: method minus raw):\n\n| method vs raw | d event sens | d FA/h mean |\n|---|---|---|")
        for k in keys[1:]:
            md.append(f"| {k} | {boot_ci(R[k][:, 0], R[keys[0]][:, 0])} | {boot_ci(R[k][:, 1], R[keys[0]][:, 1])} |")
    md.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chb-dir", type=Path); ap.add_argument("--sleep5-dir", type=Path); ap.add_argument("--sleep30-dir", type=Path)
    ap.add_argument("--ladder", nargs="*", default=[], help="name=dir pairs, first one is the comparator (raw)"); ap.add_argument("--report", type=Path, required=True); ap.add_argument("--name", default="")
    a = ap.parse_args(); md = [f"## A3 {a.name}\n"]; J: dict = {}
    if a.chb_dir:
        chb(load(a.chb_dir), md, J)
    for nm, p in (("5", a.sleep5_dir), ("30", a.sleep30_dir)):
        if p and any(p.glob("*.npz")):
            sleep(load(p), md, J, nm)
    if a.ladder:
        ladder({kv.split("=")[0]: Path(kv.split("=", 1)[1]) for kv in a.ladder}, md)
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
