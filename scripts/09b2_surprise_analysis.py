#!/usr/bin/env python3
"""Track A2, stage 2: diagnostic + Tasks 1-3 on the per-window streams written by 09b_surprise_streams.py. CPU, seconds to minutes.

Diagnostic  seizure-vs-background AUROC and median ratio of the INSTANTANEOUS surprise s_t (test slices, CHB-MIT patients with a split).
Task 1      proactive drift breaker: fall back to M0 (tau 0.5) while the SLOW surprise S_t (causal rolling median over W windows; the median ignores a 15-120 s seizure spike by construction) exceeds q, with q the 99th / 99.5th percentile of
            S_t over the target's own FIT + CERTIFY windows. (W, q) per arm is chosen on the SELECT slices only. Instantaneous s_t is never used to suppress an alarm.
Task 2      label-free error detection: AUROC of s_t, S_t and ent+s_t for err = 1[argmax(p3) != y] on test slices (CHB-MIT, Sleep-EDF night 2), subject-level mean; selective error at 10/20/30% abstention.
Task 3      0-shot on the CHB-MIT patients with < 4 seizures: AUROC and event sensitivity at <= 0.5 / 1.0 FA/h for M0, s_t and the unsupervised M0 + s_t (robust-z sum, stream statistics only). The FA-capped sensitivity uses the best threshold on the
            stream, the same oracle rule for every arm, so it ranks arms and is not a deployable operating point."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ARMS = ["ent", "mahal", "mahal_pat", "persist", "ridge1", "ridge4", "jepa"]
FREE = ["ent", "mahal", "persist", "ridge4"]  # the plan's four free baselines (Ridge-AR k=4 as the Ridge arm; ridge1 is reported too)
WS, QS = (112, 225), (0.99, 0.995)
SLOW_GAP = 600.0


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


lv = _load("lv", "06b_levers.py"); lv.ALARM_MODE = "repaged"


def load(dirp: Path):
    D = []
    for f in sorted(dirp.glob("*.npz")):
        d = dict(np.load(f, allow_pickle=False)); d["id"] = f.stem; D.append(d)
    return D


def auroc(score, pos):
    ok = ~np.isnan(score); s, p = score[ok], pos[ok].astype(bool)
    n1, n0 = int(p.sum()), int((~p).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s); return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def slow(s, ts, W):
    out = np.full(len(s), np.nan); seg = np.r_[0, np.cumsum(np.diff(ts) > SLOW_GAP)]
    for g in np.unique(seg):
        ix = np.where(seg == g)[0]
        out[ix] = pd.Series(s[ix]).rolling(W, min_periods=max(8, W // 4)).median().to_numpy()
    return out



def ev_slice(d, mask, pred):
    return lv.ev({"ts_x": d["ts"][mask], "y_x": d["y"][mask].astype(int), "window_sec": d["window_sec"]}, "x", pred)


def b4_first_trip(pred, ts, k=2):
    alarms, last, fb_until, first = [], -1e18, -1e18, None
    for i in range(len(ts)):
        now = ts[i]
        if now >= fb_until and fb_until > -1e17:
            alarms, fb_until = [], -1e18
        if pred[i] and now - last > 60.0:
            last = now
            if now >= fb_until:
                alarms = [x for x in alarms if x > now - 3600.0] + [now]
                if len(alarms) > k:
                    fb_until = now + 3600.0; first = now if first is None else first
    return first


def diagnostic(D, md):
    rows = {a: [] for a in ARMS}; rat = {a: [] for a in ARMS}; names = []
    for d in D:
        t = d["slice"] == 3
        if t.sum() == 0 or (d["y"][t] == 1).sum() == 0:
            continue
        names.append(d["id"])
        for a in ARMS:
            s = d[a][t]; y = d["y"][t] == 1
            rows[a].append(auroc(s, y)); b = s[~y & ~np.isnan(s)]; z = s[y & ~np.isnan(s)]
            rat[a].append(np.median(z) / np.median(b) if len(z) and len(b) else np.nan)
    md.append(f"### Diagnostic: instantaneous s_t, seizure vs background windows ({len(names)} CHB-MIT patients with test seizures)\n\n| arm | mean AUROC (seizure > background) | median over patients of median(s | seizure)/median(s | background) |\n|---|---|---|")
    for a in ARMS:
        md.append(f"| {a} | {np.nanmean(rows[a]):.3f} | {np.nanmedian(rat[a]):.2f} |")
    md.append("")


def task1(D, md, J):
    Ds = [d for d in D if (d["slice"] == 3).any() and (d["y"][d["slice"] == 3] == 1).any()]
    ids = [d["id"] for d in Ds]
    # slow surprise and its thresholds, per patient, per arm, per W
    Sx = {(a, W, i): slow(d[a].astype(float), d["ts"], W) for a in ARMS for W in WS for i, d in enumerate(Ds)}
    thr = {}
    for (a, W, i), S in Sx.items():
        d = Ds[i]; fc = np.isin(d["slice"], (0, 2)) & ~np.isnan(S)
        for q in QS:
            thr[(a, W, q, i)] = np.quantile(S[fc], q) if fc.sum() else np.inf

    def run(arm, W, q, sl, mode):
        """per patient (sens, fa, first-trip time) for slice sl; mode 'S' (breaker only), 'B4', 'SorB4', 'base', 'M0'"""
        out = []
        for i, d in enumerate(Ds):
            m = d["slice"] == sl; ts = d["ts"][m]; m3 = d["p3"][m] > 0.5; m0 = d["p0"][m] > 0.5
            trip = np.zeros(m.sum(), bool)
            if arm:
                S = Sx[(arm, W, i)][m]; trip = np.nan_to_num(S, nan=-np.inf) > thr[(arm, W, q, i)]
            if mode == "M0":
                p = m0
            elif mode == "base":
                p = m3
            elif mode == "B4":
                p, _ = lv.watchdog(m3, m0, ts, 2)
            elif mode == "S":
                p = np.where(trip, m0, m3)
            else:  # SorB4
                b4, _ = lv.watchdog(m3, m0, ts, 2); p = np.where(trip, m0, b4)
            e = ev_slice(d, m, p)
            first_s = ts[np.argmax(trip)] if trip.any() else None
            out.append((e.sensitivity, e.fa_per_hour, e.n_events, e.detected, first_s))
        return out

    def pooled(rows):
        ne = sum(r[2] for r in rows); return (sum(r[3] for r in rows) / max(ne, 1), float(np.mean([r[1] for r in rows])))

    base_sel = pooled(run(None, 0, 0, 1, "base")); chosen = {}
    md.append(f"### Task 1: proactive drift breaker ({len(Ds)} patients)\n\nSelect-slice pooled M3 without any breaker: sens {base_sel[0]:.3f}, FA/h {base_sel[1]:.3f}. Choice rule: lowest select FA/h among (W, q) whose select sens >= that; ties -> higher q, then larger W; no config -> the highest-sens one.\n")
    for a in ARMS:
        cands = []
        for W in WS:
            for q in QS:
                s, f = pooled(run(a, W, q, 1, "S")); cands.append((s, f, W, q))
        ok = [c for c in cands if c[0] >= base_sel[0] - 1e-9]
        c = min(ok, key=lambda c: (c[1], -c[3], -c[2])) if ok else max(cands, key=lambda c: (c[0], -c[1]))
        chosen[a] = (c[2], c[3])
    ref = {"M0": run(None, 0, 0, 3, "M0"), "M3 (no breaker)": run(None, 0, 0, 3, "base"), "B4 (K=2)": run(None, 0, 0, 3, "B4")}
    b4_first = {d["id"]: b4_first_trip(d["p3"][d["slice"] == 3] > 0.5, d["ts"][d["slice"] == 3]) for d in Ds}
    res = dict(ref)
    for a in ARMS:
        W, q = chosen[a]; res[f"S[{a}] W={W} q={q}"] = run(a, W, q, 3, "S"); res[f"S[{a}] OR B4"] = run(a, W, q, 3, "SorB4")
    i6 = ids.index("chb06") if "chb06" in ids else None
    md.append("| arm | event sens | FA/h mean | FA/h max (patient) | chb06 sens / FA/h | patients tripped | median lead vs B4 first trip (min, n) |\n|---|---|---|---|---|---|---|")
    arr = {}
    for n, rows in res.items():
        s = np.array([r[0] for r in rows]); f = np.array([r[1] for r in rows]); arr[n] = (s, f)
        lead = [(b4_first[ids[i]] - r[4]) / 60.0 for i, r in enumerate(rows) if r[4] is not None and b4_first[ids[i]] is not None and n.startswith("S[") and "OR" not in n]
        trip = sum(1 for r in rows if r[4] is not None) if n.startswith("S[") and "OR" not in n else "-"
        md.append(f"| {n} | {s.mean():.3f} | {f.mean():.2f} | {f.max():.2f} ({ids[int(np.argmax(f))]}) | " + (f"{s[i6]:.2f} / {f[i6]:.2f}" if i6 is not None else "n/a") + f" | {trip} | " + (f"{np.median(lead):.0f} ({len(lead)})" if lead else "-") + " |")
    md.append("\nPaired subject bootstrap 95% CI (arm - comparator), 10,000 resamples:\n\n| arm vs comparator | d sens | d FA/h mean |\n|---|---|---|")
    def row(x, y_):
        b = lv.boot(arr[x][0], arr[y_][0], arr[x][1], arr[y_][1], n=10000); md.append(f"| {x} vs {y_} | {lv.fmt(b['sens'])} | {lv.fmt(b['fa_mean'])} |")
    names = [n for n in arr if n.startswith("S[") and "OR" not in n]
    for n in names:
        row(n, "B4 (K=2)")
    jn = [n for n in names if n.startswith("S[jepa]")][0]
    for a in ("ent", "mahal", "persist", "ridge4"):
        row(jn, [n for n in names if n.startswith(f"S[{a}]")][0])
    J["task1_chosen"] = {a: list(v) for a, v in chosen.items()}


def err_task(D, md, title, multiclass):
    rows = {k: [] for k in ARMS + ["ent+jepa", "ent+mahal", "ent+persist"] + [f"S[{a}]" for a in ("ent", "mahal", "persist", "ridge4", "jepa")]}; sel = {k: {10: [], 20: [], 30: []} for k in rows}; rnd = {10: [], 20: [], 30: []}; n_ok = 0
    for d in D:
        t = d["slice"] == 3
        if t.sum() == 0:
            continue
        pred = np.argmax(d["p3"][t], axis=1) if multiclass else (d["p3"][t] > 0.5).astype(int)
        err = pred != d["y"][t]
        if err.sum() == 0 or err.sum() == len(err):
            continue
        n_ok += 1; fc = np.isin(d["slice"], (0, 2))
        def zs(a):
            x = d[a].astype(float); mu, sd = np.nanmean(x[fc]), np.nanstd(x[fc]) + 1e-9; return (x - mu) / sd
        sc = {a: d[a][t].astype(float) for a in ARMS}
        for a in ("jepa", "mahal", "persist"):
            sc[f"ent+{a}"] = (zs("ent") + zs(a))[t]
        for a in ("ent", "mahal", "persist", "ridge4", "jepa"):
            sc[f"S[{a}]"] = slow(d[a].astype(float), d["ts"], 112)[t]
        for k, s in sc.items():
            rows[k].append(auroc(s, err))
            ok = ~np.isnan(s)
            for A in (10, 20, 30):
                cut = np.quantile(s[ok], 1 - A / 100); keep = ok & (s <= cut) | ~ok
                sel[k][A].append(err[keep].mean())
        for A in (10, 20, 30):
            rnd[A].append(err.mean())
    md.append(f"### {title}: {n_ok} subjects with both correct and wrong windows in test\n\n| score | mean AUROC for err | selective error @10% | @20% | @30% abstention |\n|---|---|---|---|---|")
    md.append(f"| (no abstention / random) | 0.500 | {np.mean(rnd[10]):.4f} | {np.mean(rnd[20]):.4f} | {np.mean(rnd[30]):.4f} |")
    for k in rows:
        md.append(f"| {k} | {np.nanmean(rows[k]):.3f} | " + " | ".join(f"{np.mean(sel[k][A]):.4f}" for A in (10, 20, 30)) + " |")
    md.append("")
    return rows


def task3(D, md):
    Dx = [d for d in D if (d["slice"] == -1).all()]
    md.append(f"### Task 3: 0-shot, the {len(Dx)} patients with < 4 seizures ({', '.join(d['id'] for d in Dx)})\n")
    def rz(x):
        m = np.nanmedian(x); sd = 1.4826 * np.nanmedian(np.abs(x - m)) + 1e-9; return (x - m) / sd
    out = {}
    for d in Dx:
        y = d["y"] == 1; lg = np.log(np.clip(d["p0"], 1e-9, 1 - 1e-9) / np.clip(1 - d["p0"], 1e-9, 1))
        sc = {"M0": d["p0"].astype(float)}
        for a in ARMS:
            sc[a] = d[a].astype(float)
        for a in ("jepa", "mahal", "persist", "ent"):
            sc[f"M0 + {a}"] = rz(lg) + rz(d[a].astype(float))
        for k, s in sc.items():
            if not np.isfinite(s).any():
                continue  # mahal_pat needs a fit slice: absent for the unsplit patients
            s = np.where(np.isnan(s), -np.inf, s); r = {"auroc": auroc(np.where(np.isfinite(s), s, np.nan), y)}
            qs = np.quantile(s[np.isfinite(s)], np.linspace(0.90, 0.9999, 120)); best = {0.5: 0.0, 1.0: 0.0}
            for thr_ in qs:
                e = lv.ev({"ts_x": d["ts"], "y_x": d["y"].astype(int), "window_sec": d["window_sec"]}, "x", s > thr_)
                for tgt in best:
                    if e.fa_per_hour <= tgt:
                        best[tgt] = max(best[tgt], e.sensitivity)
            r["s05"], r["s10"] = best[0.5], best[1.0]; out.setdefault(k, []).append((d["id"], r))
    md.append("| score | mean AUROC | event sens at <= 0.5 FA/h | at <= 1.0 FA/h | per-patient AUROC |\n|---|---|---|---|---|")
    for k, v in out.items():
        md.append(f"| {k} | {np.nanmean([r['auroc'] for _, r in v]):.3f} | {np.mean([r['s05'] for _, r in v]):.2f} | {np.mean([r['s10'] for _, r in v]):.2f} | " + ", ".join(f"{i}:{r['auroc']:.2f}" for i, r in v) + " |")
    md.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chb-dir", type=Path, required=True); ap.add_argument("--sleep-dir", type=Path, default=None); ap.add_argument("--report", type=Path, required=True); ap.add_argument("--name", default="")
    a = ap.parse_args(); md = [f"## A2 {a.name}\n"]; J: dict = {}
    D = load(a.chb_dir)
    diagnostic(D, md); task1(D, md, J); err_task([d for d in D if (d["slice"] == 3).any()], md, "Task 2 (CHB-MIT, errors of M3 at tau 0.5)", False)
    if a.sleep_dir and any(a.sleep_dir.glob("*.npz")):
        err_task(load(a.sleep_dir), md, "Task 2 (Sleep-EDF night 2, errors of M3 argmax)", True)
    task3(D, md)
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
