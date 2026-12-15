#!/usr/bin/env python3
"""Part 4 (EXPLORATORY, prompted by the Part 1 autopsy; not pre-registered in the plan): a deterministic signal-quality gate in front of the certified M3 score.

Per window, from raw unfiltered 8 s waveforms (15e): EMG ratio 25-45/1-25 Hz, single-channel dominance (variance ratio > 10 or top-1 share > 0.5), rail > 1000 uV.
Thresholds come from select-slice BACKGROUND windows only (label 0, pooled over patients); the dominance and rail cut-offs are the fixed ones of the autopsy.
Rules: emg_p90 / emg_p95 / emg_p99, dom, rail1000, chan (dom or rail1000), any (emg_p95 or dom or rail1000).
Modes (both always tested, so a gate never silently drops seizures):
  hard : a flagged window can never raise an alarm (M3 and the B4 fallback are both gated)
  m0   : a flagged window is scored by the ungated M0 head instead of M3 (soft tag, fallback to M0); B4 unchanged
The (rule, mode) is chosen strictly on the select slice by pooled valid-FROC sensitivity at mean FA/h <= 0.25 (predicted-positive fraction <= 5%), "none" included; ties go to none, then the rule that flags fewer windows.
Test: 60 s re-paged valid FROC, M3 at tau 0.5, M3 + B4 (K=2), paired subject bootstrap (10,000 resamples). Seizure EVENTS lost per patient are listed, for each mode, at tau 0.5.

usage: python scripts/15f_sqi_gate_eval.py --scores-dir R/cb_scores_s1 --sqi-dir R/sqi --name CBraMod --report R/sqi/part4_cb.md
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DOM_RATIO, DOM_SHARE, RAIL = 10.0, 0.5, 1000.0
RULES = ("emg_p90", "emg_p95", "emg_p99", "dom", "rail1000", "chan", "any")


def load_mod(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def attach(D, sqi_dir: Path):
    """add per-window metric arrays aligned to ts_sel / ts_tst"""
    keys = ["dom_ratio", "top1_share", "rail1000", "emg", "flat"]
    for d in D:
        z = np.load(sqi_dir / f"{d['id']}.npz"); ts = z["ts"]
        for sl in ("sel", "tst"):
            q = np.round(d[f"ts_{sl}"], 3); i = np.clip(np.searchsorted(ts, q), 0, len(ts) - 1); assert np.allclose(ts[i], q, atol=1e-3), d["id"]
            for k in keys:
                d[f"{k}_{sl}"] = z[k][i]
    return D


def flags(d, sl: str, rule: str, thr: dict) -> np.ndarray:
    dom = (d[f"dom_ratio_{sl}"] > DOM_RATIO) | (d[f"top1_share_{sl}"] > DOM_SHARE); rail = d[f"rail1000_{sl}"] > 0; e = lambda p: d[f"emg_{sl}"] > thr[p]
    f = {"emg_p90": e("p90"), "emg_p95": e("p95"), "emg_p99": e("p99"), "dom": dom, "rail1000": rail, "chan": dom | rail, "any": e("p95") | dom | rail}[rule]
    return np.where(np.isfinite(d[f"emg_{sl}"]), f, False)


def gated(d, rule: str, mode: str, thr: dict) -> dict:
    """a copy of d whose M3 (and M0) scores are replaced per the gate; sel and tst"""
    g = dict(d)
    for sl in ("sel", "tst"):
        fl = flags(d, sl, rule, thr); m3, m0 = d[f"single_m3_{sl}"], d[f"single_m0_{sl}"]
        if mode == "hard":
            g[f"single_m3_{sl}"] = np.where(fl, -1.0, m3); g[f"single_m0_{sl}"] = np.where(fl, -1.0, m0)
        else:
            g[f"single_m3_{sl}"] = np.where(fl, m0, m3)
    return g


def events(ts, y, pred):
    """per true event (runs of seizure windows closer than 60 s): detected? and the share of its windows that are predicted positive"""
    o = np.argsort(ts, kind="stable"); t, yt, yp = ts[o], y[o] == 1, pred[o] == 1
    pos = np.where(yt)[0]; out = []
    if len(pos):
        a = 0
        for i in range(1, len(pos) + 1):
            if i == len(pos) or t[pos[i]] - t[pos[i - 1]] > 60.0:
                ix = pos[a:i]; out.append((float(t[ix[0]]), bool(yp[ix].any()), len(ix))); a = i
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, required=True); ap.add_argument("--sqi-dir", type=Path, required=True); ap.add_argument("--name", default=""); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(); p = load_mod("p13", "13_dense_persistence.py")
    D = attach(p.load(a.scores_dir), a.sqi_dir); ids = [d["id"] for d in D]
    bg = np.concatenate([d["emg_sel"][(d["y_sel"] == 0) & np.isfinite(d["emg_sel"])] for d in D])
    thr = {f"p{q}": float(np.percentile(bg, q)) for q in (90, 95, 99)}
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(D), len(D)) for _ in range(10000)]; allp = np.arange(len(D))

    def sel_stat(DD, budget=0.25):
        det = np.zeros(len(p.TAUS)); n_ev = 0.0; fa = np.zeros(len(p.TAUS)); ppf = np.zeros(len(p.TAUS)); n_win = 0.0; hrs = 0.0
        for d in DD:
            sc = d["single_m3_sel"]
            for j, tau in enumerate(p.TAUS):
                pr = sc > tau; e = p.ev(d, "sel", pr); det[j] += e.detected; fa[j] += e.false_alarms; ppf[j] += pr.sum()
                if j == 0:
                    n_ev += e.n_events; hrs += e.hours; n_win += len(sc)
        s, f, q = det / max(n_ev, 1), fa / max(hrs, 1e-9), ppf / max(n_win, 1); ok = (q <= 0.05) & (f <= budget)
        return float(s[ok].max()) if ok.any() else float("nan")

    base_sel = sel_stat(D); rows = [("none", "-", base_sel, 0.0)]
    for r in RULES:
        share = float(np.mean(np.concatenate([flags(d, "sel", r, thr) for d in D])))
        for m in ("hard", "m0"):
            rows.append((r, m, sel_stat([gated(d, r, m, thr) for d in D]), share))
    best = {m: max((x for x in rows if x[1] == m and np.isfinite(x[2])), key=lambda x: (x[2], -x[3]), default=None) for m in ("hard", "m0")}
    overall = max([r for r in rows if np.isfinite(r[2])], key=lambda x: (x[2], x[0] == "none", -x[3]))
    cell = lambda c, c0, b: (p.stat(c, allp, b), *np.percentile([x for x in (p.stat(c, i, b) - p.stat(c0, i, b) for i in boot) if np.isfinite(x)], [2.5, 97.5]))
    ci = lambda x: np.percentile([x[i].mean() for i in boot], [2.5, 97.5]); j5 = int(np.argmin(np.abs(p.TAUS - 0.5)))
    cb, bb4 = p.curves(D, 1, 1), p.b4_curve(D, 1, 1)
    md = [f"## Part 4 (exploratory): deterministic signal-quality gate, {a.name} ({len(D)} patients)", "",
          "Prompted by the Part 1 autopsy (not in the plan's pre-registered list). Thresholds from select-slice background only: "
          f"EMG ratio p90 {thr['p90']:.3f}, p95 {thr['p95']:.3f}, p99 {thr['p99']:.3f} (background windows {len(bg)}); dominance (ratio > {DOM_RATIO:g} or top-1 share > {DOM_SHARE:g}) and rail > {RAIL:g} uV fixed as in the autopsy.", "",
          "### Selection on the select slice (pooled valid-FROC sensitivity at mean FA/h <= 0.25, predicted-positive <= 5%)", "", "| rule | mode | select sensitivity | share of select windows flagged |", "|---|---|---|---|"]
    for r, m, s, sh in rows:
        mark = " (chosen overall)" if (r, m) == (overall[0], overall[1]) else (" (best of mode)" if best.get(m) and (r, m) == (best[m][0], best[m][1]) else "")
        md.append(f"| {r}{mark} | {m} | {s:.3f} | {100 * sh:.1f}% |")
    md += ["", "### Test slice, valid-FROC sensitivity (M3), difference vs ungated with paired 95% CI", "", "| config | <= 0.25 | diff [95% CI] | <= 0.35 | diff [95% CI] | <= 0.50 | diff [95% CI] |", "|---|---|---|---|---|---|---|",
           "| ungated baseline | " + " | ".join(f"{p.stat(cb, allp, b):.3f} | |" for b in (0.25, 0.35, 0.50)) + " |"]
    res = {}
    for m, x in best.items():
        if x is None or x[0] == "none":
            continue
        G = [gated(d, x[0], m, thr) for d in D]; c, c4 = p.curves(G, 1, 1), p.b4_curve(G, 1, 1); res[m] = (x, G, c, c4)
        cs = [(b, cell(c, cb, b)) for b in (0.25, 0.35, 0.50)]
        md.append(f"| {x[0]} / {m} | " + " | ".join(f"{v[0]:.3f} | {v[0] - p.stat(cb, allp, b):+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |" for b, v in cs).rstrip(" |") + " |")
    md += ["", "### Supplementary, NOT selected: every rule and mode on the test slice (M3; diff vs ungated [paired 95% CI]; tau 0.5 columns are M3 without B4)", "",
           "| rule | mode | test flagged | <= 0.25 diff | tau 0.5 sensitivity diff | tau 0.5 FA/h diff | seizure windows flagged | seizure events with > half flagged |", "|---|---|---|---|---|---|---|---|"]
    for r in RULES:
        for m in ("hard", "m0"):
            G = [gated(d, r, m, thr) for d in D]; c = p.curves(G, 1, 1); rr = cell(c, cb, 0.25)
            ds, df = c["sens"][:, j5] - cb["sens"][:, j5], c["fa"][:, j5] - cb["fa"][:, j5]
            fl = [flags(d, "tst", r, thr) for d in D]; tf = float(np.mean(np.concatenate(fl))); sz = np.concatenate([f[d["y_tst"] == 1] for f, d in zip(fl, D)])
            evf = [float(np.mean([f[(d["y_tst"] == 1) & (d["ts_tst"] >= t0) & (d["ts_tst"] <= t0 + 36000)][:n]]) if n else 0.0) for f, d in zip(fl, D) for (t0, _, n) in events(d["ts_tst"], d["y_tst"], d["single_m3_tst"] > 0.5)]
            md.append(f"| {r} | {m} | {100 * tf:.1f}% | {rr[0] - p.stat(cb, allp, 0.25):+.3f} [{rr[1]:+.3f}, {rr[2]:+.3f}] | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] | {100 * sz.mean():.1f}% | {sum(x > 0.5 for x in evf)} of {len(evf)} |")
    md += ["", "### Tau 0.5, paired over patients", "", "| config | operating point | metric | ungated | gated | difference [95% CI] |", "|---|---|---|---|---|---|"]
    ok = {}
    for m, (x, G, c, c4) in res.items():
        for lab, c0, c1 in (("M3", cb, c), ("M3 + B4 (K=2)", bb4, c4)):
            ds, df = c1["sens"][:, j5] - c0["sens"][:, j5], c1["fa"][:, j5] - c0["fa"][:, j5]
            md.append(f"| {x[0]} / {m} | {lab} | sensitivity | {c0['sens'][:, j5].mean():.3f} | {c1['sens'][:, j5].mean():.3f} | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] |")
            md.append(f"| {x[0]} / {m} | {lab} | FA/h | {c0['fa'][:, j5].mean():.3f} | {c1['fa'][:, j5].mean():.3f} | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] |")
            ok[(m, lab)] = ci(df)[1] < 0 and ci(ds)[0] >= -0.05
    md += ["", "### Seizure events lost to the gate at tau 0.5 (M3; events detected ungated and not detected gated), and how much of each event the gate flags", ""]
    for m, (x, G, c, c4) in res.items():
        lost, n_det, flagged_ev = [], 0, []
        for d, g in zip(D, G):
            e0 = events(d["ts_tst"], d["y_tst"], d["single_m3_tst"] > 0.5); e1 = events(g["ts_tst"], g["y_tst"], g["single_m3_tst"] > 0.5); fl = flags(d, "tst", x[0], thr)
            for (t0, d0, n), (_, d1, _) in zip(e0, e1):
                ysz = d["y_tst"] == 1; in_ev = ysz & (np.abs(d["ts_tst"] - t0) < 1e9)  # share flagged, event-local
                o = np.argsort(d["ts_tst"], kind="stable"); tt, yy, ff = d["ts_tst"][o], d["y_tst"][o], fl[o]
                idx = np.where((yy == 1) & (tt >= t0))[0]
                # the event's windows: consecutive true windows from t0 with gaps <= 60 s
                run = [idx[0]]
                for q in idx[1:]:
                    if tt[q] - tt[run[-1]] > 60.0:
                        break
                    run.append(q)
                fs = float(ff[run].mean()); n_det += int(d0)
                if d0 and not d1:
                    lost.append((d["id"], t0, fs))
                flagged_ev.append(fs)
        md.append(f"**{x[0]} / {m}**: ungated detected {n_det}; lost {len(lost)}" + (": " + ", ".join(f"{i} (t={t:.0f} s, {100 * s:.0f}% of its windows flagged)" for i, t, s in lost) if lost else "") +
                  f". Share of seizure windows flagged, mean over {len(flagged_ev)} test events {100 * np.mean(flagged_ev):.1f}%; events with more than half their windows flagged: {sum(f > 0.5 for f in flagged_ev)}.")
    md += ["", "### Verdict against the Part 2 bars (FROC <= 0.25 with paired CI above 0, or FA/h CI below 0 with sensitivity CI lower bound >= -0.05)", ""]
    for m, (x, G, c, c4) in res.items():
        r = cell(c, cb, 0.25); pa = r[1] > 0
        md.append(f"- {x[0]} / {m}: FROC<=0.25 {r[0]:.3f} ({r[0] - p.stat(cb, allp, 0.25):+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]) -> {'PASS' if pa else 'no'}; FA/h reduction at tau 0.5: " + ", ".join(f"{lab} {'PASS' if ok[(m, lab)] else 'no'}" for lab in ("M3", "M3 + B4 (K=2)")))
    any_pass = any((cell(res[m][2], cb, 0.25)[1] > 0) or any(ok[(m, l)] for l in ("M3", "M3 + B4 (K=2)")) for m in res)
    md += [f"- select-slice winner: {overall[0]} / {overall[1]}" + (" (no gate beats ungated on select)" if overall[0] == "none" else ""), f"- overall: **{'PASS (exploratory; would need a pre-registered confirmation)' if any_pass else 'FAIL: documented negative result'}**"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
