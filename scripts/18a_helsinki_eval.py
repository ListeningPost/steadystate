#!/usr/bin/env python3
"""Helsinki neonatal benchmark, pre-registered evaluation (PLAN-steadystate-helsinki-and-lejepa-v2.md, Part 1). Nothing is tuned here.

cohort statistics first; then
  1A  the M0 -> M1 -> M3 -> M3 + B4 ladder per encoder (pretrained CBraMod, LaBraM) on the neonates the UNCHANGED 06a split rule makes eligible (>= 4 events, events closer than 300 s merge), plus the LOSO-M0 false-alarm rate on the seizure-free neonates
  1B  locked external validation: pretrained CBraMod (single) vs FA4a (single) vs Arm 3 (FA4a + concat38): all-79 LOSO M0 (valid FROC on the seizure neonates and on all 79 with the seizure-free neonates in the false-alarm denominator, event and window AUROC),
      the CHB-MIT-trained M0 head scoring Helsinki, and M3 / M3 + B4 on the eligible neonates
  1C  (secondary) inter-rater disagreement vs predictive entropy and a frozen Mondrian conformal abstention (alpha 0.05, alpha_sz 0.15) warm-started from the other neonates' out-of-fold LOSO scores
"beats" = higher point estimate AND paired 95% CI excluding zero (10,000 subject-level resamples)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).parent


def lm(n, f):
    s = importlib.util.spec_from_file_location(n, H / f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m  # type: ignore[union-attr]


def ld(d: Path):
    return [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(d.glob("*.npz"))]


def n_events(ts, y, gap=60.0):
    p = np.where(y == 1)[0]
    return 0 if len(p) == 0 else 1 + int((np.diff(np.sort(ts[p])) > gap).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("pre", "a4", "lb", "chb-pre", "chb-a4", "m3-pre", "m3-a4", "m3-lb", "report"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--save-scores", type=Path, default=None)
    a = ap.parse_args(); p = lm("p13", "13_dense_persistence.py"); d15 = lm("d15", "15d_baseline_displacement.py"); bm = lm("bm", "02_run_benchmark.py"); s17 = lm("s17", "17_siena_eval.py"); s17.d15 = d15
    from steadystate import MondrianConformalRiskController, fit_global_head
    from scipy.stats import rankdata

    TA = p.TAUS; j5 = int(np.argmin(np.abs(TA - 0.5)))
    # ---- cohort statistics -------------------------------------------------------------------------------------------------------------------------------------
    S = ld(a.pre); ids = [d["id"] for d in S]; n = len(ids)
    ev60 = {d["id"]: n_events(d["timestamp_sec"], d["y"], 60.0) for d in S}; ev300 = {d["id"]: n_events(d["timestamp_sec"], d["y"], 300.0) for d in S}
    hrs = sum(len(d["y"]) for d in S) * 8 / 3600
    scored = sorted(f.stem for f in ((a.m3_pre / "single") if (a.m3_pre / "single").exists() else a.m3_pre).glob("*.npz")); free = [i for i in ids if ev60[i] == 0]; seiz = [i for i in ids if ev60[i] > 0]; elig = [i for i in ids if ev300[i] >= 4]  # candidates; the scored subset is `scored`
    md = ["## Helsinki neonatal benchmark (Zenodo 4940267, CC-BY-4.0)", "", "### Cohort statistics (before any score)", "",
          f"- {n} neonates, {hrs:.1f} h recorded in 8 s windows (majority label: >= 2 of 3 experts per second; a window is positive when any of its seconds is)",
          f"- seizure-free neonates: {len(free)}; with 1 to 3 events (60 s merge): {sum(0 < ev60[i] < 4 for i in ids)}; with >= 4 events (60 s merge): {sum(ev60[i] >= 4 for i in ids)}; total events {sum(ev60.values())} (60 s merge)",
          f"- with >= 4 events when events closer than 300 s merge: {len(elig)} neonates ({', '.join(elig)}); of these, the unchanged 06a split code produced scores for n_elig = {len(scored)} ({', '.join(scored)}; the rest fail a slice-size check); with the plan's 60 s event definition {sum(ev60[i] >= 4 for i in ids)} neonates would have >= 4, but the unchanged split code merges at 300 s, so the 06a number is the one used", ""]
    rng = np.random.default_rng(0); boot_all = [rng.integers(0, n, n) for _ in range(10000)]
    ix_s = np.array([i for i, x in enumerate(ids) if x in seiz]); sid = {x: i for i, x in enumerate(ids)}
    # ---- curves with seizure-free handling ---------------------------------------------------------------------------------------------------------------------
    def asd(r):
        return s17.as_d(r)

    def curves(D):
        sens = np.full((len(D), len(TA)), np.nan); fa = np.zeros((len(D), len(TA))); ppf = np.zeros_like(fa)
        for i, d in enumerate(D):
            sc = d["single_m3_tst"]
            for j, tau in enumerate(TA):
                pr = sc > tau; e = p.ev(d, "tst", pr); sens[i, j] = e.sensitivity; fa[i, j] = e.fa_per_hour; ppf[i, j] = pr.mean()
        return {"sens": sens, "fa": fa, "ppf": ppf}

    def stat(c, idx, b):
        s = np.nanmean(c["sens"][idx], axis=0) if np.isfinite(c["sens"][idx]).any() else np.full(len(TA), np.nan); f, q = c["fa"][idx].mean(0), c["ppf"][idx].mean(0)
        ok = (q <= 0.05) & (f <= b) & np.isfinite(s)
        return float(s[ok].max()) if ok.any() else float("nan")

    def pb(c1, c0, idx_pool, b):
        v1, v0 = stat(c1, idx_pool, b), stat(c0, idx_pool, b)
        dd = [x for x in (stat(c1, idx_pool[bt], b) - stat(c0, idx_pool[bt], b) for bt in (rng2.integers(0, len(idx_pool), len(idx_pool)) for _ in range(2000))) if np.isfinite(x)]
        lo, hi = np.percentile(dd, [2.5, 97.5]) if dd else (float("nan"), float("nan")); return v0, v1, lo, hi
    rng2 = np.random.default_rng(1)

    # ---- 1B all-79 LOSO M0 and cross-age -----------------------------------------------------------------------------------------------------------------------
    arms = {"pretrained": s17.m0_scores(bm, fit_global_head, a.pre, a.chb_pre, "single"), "FA4a": s17.m0_scores(bm, fit_global_head, a.a4, a.chb_a4, "single"), "Arm 3": s17.m0_scores(bm, fit_global_head, a.a4, a.chb_a4, "concat")}
    if a.save_scores:
        a.save_scores.mkdir(parents=True, exist_ok=True)
        for arm, R in arms.items():
            for mode, L in R.items():
                for r in L:
                    np.savez_compressed(a.save_scores / f"{arm.replace(' ', '')}_{mode}_{r['id']}.npz", **r)
    pass_1b = []
    for mode, lab in (("loso", "LOSO M0 (head from the other 78 neonates)"), ("chb", "CHB-MIT-trained M0 head (cross-age zero-shot)")):
        C = {k: curves([asd(r) for r in R[mode]]) for k, R in arms.items()}
        md += [f"### 1B. {lab}", "", "| metric | pretrained | FA4a | Arm 3 | FA4a - pretrained [95% CI] | Arm 3 - pretrained [95% CI] |", "|---|---|---|---|---|---|"]
        for pool_name, pool in (("seizure neonates only", ix_s), ("all 79 (seizure-free in the FA denominator)", np.arange(n))):
            for b in (0.25, 0.50):
                r1, r2 = pb(C["FA4a"], C["pretrained"], pool, b), pb(C["Arm 3"], C["pretrained"], pool, b)
                md.append(f"| valid FROC <= {b:g} FA/h, {pool_name} | {r1[0]:.3f} | {r1[1]:.3f} | {r2[1]:.3f} | {r1[1] - r1[0]:+.3f} [{r1[2]:+.3f}, {r1[3]:+.3f}] | {r2[1] - r2[0]:+.3f} [{r2[2]:+.3f}, {r2[3]:+.3f}] |")
                if mode == "loso" and pool_name.startswith("all"):
                    pass_1b += [(f"FA4a FROC<={b:g}", r1[1] - r1[0], r1[2]), (f"Arm 3 FROC<={b:g}", r2[1] - r2[0], r2[2])]
        au = {k: {"event": np.array([s17.event_auroc(r["ts"], r["y"], r["p"]) if (r["y"] == 1).any() else np.nan for r in R[mode]]), "window": np.array([s17.window_auroc(r["y"], r["p"]) for r in R[mode]])} for k, R in arms.items()}
        for kk in ("event", "window"):
            x0, x1, x2 = au["pretrained"][kk], au["FA4a"][kk], au["Arm 3"][kk]
            def cdiff(x):
                dd = np.array([np.nanmean((x - x0)[bt]) for bt in (rng2.integers(0, n, n) for _ in range(5000))]); return np.nanmean(x - x0), *np.percentile(dd, [2.5, 97.5])
            c1, c2 = cdiff(x1), cdiff(x2)
            md.append(f"| {kk} AUROC (mean over seizure neonates) | {np.nanmean(x0):.3f} | {np.nanmean(x1):.3f} | {np.nanmean(x2):.3f} | {c1[0]:+.3f} [{c1[1]:+.3f}, {c1[2]:+.3f}] | {c2[0]:+.3f} [{c2[1]:+.3f}, {c2[2]:+.3f}] |")
            if mode == "loso" and kk == "event":
                pass_1b += [("FA4a event AUROC", c1[0], c1[1]), ("Arm 3 event AUROC", c2[0], c2[1])]
        if mode == "loso":
            fi = [sid[x] for x in free]
            md += ["", f"Seizure-free specificity: LOSO M0 false alarms per hour at tau 0.5 on the {len(free)} seizure-free neonates (mean / median / worst): " + "; ".join(f"{k} {C[k]['fa'][fi, j5].mean():.2f} / {np.median(C[k]['fa'][fi, j5]):.2f} / {C[k]['fa'][fi, j5].max():.2f}" for k in C), ""]
            loso_scores = arms
        else:
            md.append("")
    # ---- 1A + 1B M3 ladder on the eligible neonates ------------------------------------------------------------------------------------------------------------
    def heads(dirp):
        D = [d for d in ld(dirp) if d["id"] in elig]
        def swap(h):
            return [d | {"single_m3_tst": d[f"single_{h}_tst"], "single_m3_sel": d[f"single_{h}_sel"]} for d in D]
        return D, swap("m0"), swap("m1"), swap("m3")
    md += ["### 1A. Ladder on the eligible neonates (unchanged solver, gate and B4; tau 0.5; paired over neonates)", ""]
    ladder = {}
    for enc, dirp in (("CBraMod (pretrained)", a.m3_pre), ("LaBraM (pretrained)", a.m3_lb)):
        D, D0, D1, D3 = heads(dirp)
        if not D:
            md.append(f"{enc}: no eligible neonate scored"); continue
        m = len(D); bt = [np.random.default_rng(2).integers(0, m, m) for _ in range(1)]; r3 = np.random.default_rng(2); bts = [r3.integers(0, m, m) for _ in range(10000)]
        c0, c1, c3 = p.curves(D0, 1, 1), p.curves(D1, 1, 1), p.curves(D3, 1, 1); b3 = p.b4_curve(D3, 1, 1)
        ci = lambda x: np.percentile([x[i].mean() for i in bts], [2.5, 97.5])
        gate = float(np.mean([int(d["single_gate_passed"]) for d in D]))
        md += [f"**{enc}**, n = {m}{' (under-powered: fewer than 8 eligible)' if m < 8 else ''}, gate pass rate {gate:.2f}", "", "| ladder step | event sensitivity | FA/h (mean) | worst-patient FA/h |", "|---|---|---|---|"]
        for lab, c in (("M0", c0), ("M1 (naive probe)", c1), ("M3", c3), ("M3 + B4 (K=2)", b3)):
            md.append(f"| {lab} | {c['sens'][:, j5].mean():.3f} | {c['fa'][:, j5].mean():.3f} | {c['fa'][:, j5].max():.2f} |")
        for lab, cx, cy in (("M3 - M0", c3, c0), ("M3 - M1", c3, c1)):
            ds, df = cx["sens"][:, j5] - cy["sens"][:, j5], cx["fa"][:, j5] - cy["fa"][:, j5]
            md.append(f"| {lab} | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] | |")
        allp = np.arange(m)
        md.append("| valid FROC (M3) <= 0.25 / 0.35 / 0.50 | " + " / ".join(f"{p.stat(c3, allp, b):.3f}" for b in (0.25, 0.35, 0.50)) + " | | |")
        ds1, df1 = c3["sens"][:, j5] - c1["sens"][:, j5], c3["fa"][:, j5] - c1["fa"][:, j5]; ds0 = c3["sens"][:, j5] - c0["sens"][:, j5]
        ladder[enc] = (ci(ds1)[0] > 0 and ds1.mean() > 0) or (ds0.mean() >= 0 and ci(df1)[1] <= 0)
        md.append("")
    md.append(f"Bar 1A (M3 beats M1 on event sensitivity with the paired CI above 0, or M3 matches/beats M0 on sensitivity while its FA/h difference to M1 has the CI at or below 0): " + ", ".join(f"{k} **{'PASS' if v else 'no'}**" for k, v in ladder.items()) + "\n")
    md += ["### 1B. M3 and M3 + B4 on the eligible neonates, pretrained CBraMod vs FA4a vs Arm 3 (tau 0.5)", ""]
    Dp = [d for d in ld(a.m3_pre / "single") if d["id"] in elig] if (a.m3_pre / "single").exists() else [d for d in ld(a.m3_pre) if d["id"] in elig]
    Da = [d for d in ld(a.m3_a4 / "single") if d["id"] in elig]; D3 = [d for d in ld(a.m3_a4 / "concat38") if d["id"] in elig]
    common = sorted({d["id"] for d in Dp} & {d["id"] for d in Da} & {d["id"] for d in D3}); sel = lambda D: [d for d in D if d["id"] in common]; Dp, Da, D3 = sel(Dp), sel(Da), sel(D3); m = len(common)
    if m:
        r3 = np.random.default_rng(3); bts = [r3.integers(0, m, m) for _ in range(10000)]; ci = lambda x: np.percentile([x[i].mean() for i in bts], [2.5, 97.5]); allp = np.arange(m)
        CC = {"pretrained": (p.curves(Dp, 1, 1), p.b4_curve(Dp, 1, 1)), "FA4a": (p.curves(Da, 1, 1), p.b4_curve(Da, 1, 1)), "Arm 3": (p.curves(D3, 1, 1), p.b4_curve(D3, 1, 1))}
        md += [f"n = {m}: {', '.join(common)}", "", "| arm | FROC <= 0.25 / 0.35 / 0.50 | M3 sens / FA/h | M3 + B4 sens / FA/h / worst | M3 + B4 sens diff vs pretrained [CI] | FA/h diff [CI] |", "|---|---|---|---|---|---|"]
        for k, (c, b4) in CC.items():
            e = "" if k == "pretrained" else f"{(b4['sens'][:, j5] - CC['pretrained'][1]['sens'][:, j5]).mean():+.3f} [{ci(b4['sens'][:, j5] - CC['pretrained'][1]['sens'][:, j5])[0]:+.3f}, {ci(b4['sens'][:, j5] - CC['pretrained'][1]['sens'][:, j5])[1]:+.3f}] | {(b4['fa'][:, j5] - CC['pretrained'][1]['fa'][:, j5]).mean():+.3f} [{ci(b4['fa'][:, j5] - CC['pretrained'][1]['fa'][:, j5])[0]:+.3f}, {ci(b4['fa'][:, j5] - CC['pretrained'][1]['fa'][:, j5])[1]:+.3f}]"
            md.append(f"| {k} | " + " / ".join(f"{p.stat(c, allp, b):.3f}" for b in (0.25, 0.35, 0.50)) + f" | {c['sens'][:, j5].mean():.3f} / {c['fa'][:, j5].mean():.2f} | {b4['sens'][:, j5].mean():.3f} / {b4['fa'][:, j5].mean():.2f} / {b4['fa'][:, j5].max():.2f} | {e or ' | '}".rstrip() + " |")
        for k in ("FA4a", "Arm 3"):
            cx, c0 = CC[k][0], CC["pretrained"][0]
            for b in (0.25, 0.50):
                dd = [x for x in (p.stat(cx, i, b) - p.stat(c0, i, b) for i in bts) if np.isfinite(x)]
                if dd:
                    lo, hi = np.percentile(dd, [2.5, 97.5]); md.append(f"- {k} M3 valid FROC <= {b:g}: {p.stat(cx, allp, b) - p.stat(c0, allp, b):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # ---- 1C -----------------------------------------------------------------------------------------------------------------------------------------------------
    md += ["", "### 1C (secondary). Inter-rater disagreement vs predictive entropy and Mondrian abstention (LOSO M0, pretrained CBraMod)", ""]
    R = {r["id"]: r for r in arms["pretrained"]["loso"]}; NE = {d["id"]: d["n_experts"] for d in S}
    pool_s = {0: [], 1: []}
    for i in ids:
        pp = R[i]["p"]; yy = R[i]["y"]
        pool_s[0] += list(1.0 - (1.0 - pp)[yy == 0]); pool_s[1] += list(1.0 - pp[yy == 1])
    ab_d, ab_u, aur = [], [], []
    for i in ids:
        pp, yy, ne = R[i]["p"], R[i]["y"], NE[i]; dis = (ne == 1) | (ne == 2); una = (ne == 0) | (ne == 3)
        if dis.sum() < 3 or una.sum() < 3:
            continue
        ctrl = MondrianConformalRiskController(2, alpha_target=0.05, frozen=True, class_alpha={1: 0.15}, class_window={0: 20000, 1: 20000})
        # warm start from the OTHER neonates' out-of-fold LOSO scores (the heads that produced them saw this neonate's data: a disclosed, secondary-analysis caveat)
        for c in (0, 1):
            oth = np.concatenate([1.0 - (1.0 - R[j]["p"] if c == 0 else R[j]["p"])[R[j]["y"] == c] for j in ids if j != i])
            ctrl.warm_start(c, np.random.default_rng(i.__hash__() % 2**32).choice(oth, size=min(len(oth), 20000), replace=False) if len(oth) else oth)
        ab = np.array([ctrl.predict_set(np.array([1 - q, q]))[1] for q in pp]); ab_d.append(ab[dis].mean()); ab_u.append(ab[una].mean())
        Hh = -(pp * np.log(pp + 1e-12) + (1 - pp) * np.log(1 - pp + 1e-12)); lab = dis[dis | una].astype(int); sc = Hh[dis | una]; r = rankdata(sc)
        aur.append((r[lab == 1].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))
    if ab_d:
        d_ = np.array(ab_d) - np.array(ab_u); m = len(d_); r4 = np.random.default_rng(4); bb = [r4.integers(0, m, m) for _ in range(10000)]
        md += [f"{m} neonates with at least 3 disagreement and 3 unanimous windows. Abstention rate on disagreement windows {np.mean(ab_d):.3f} vs unanimous windows {np.mean(ab_u):.3f}; difference {d_.mean():+.3f} [{np.percentile([d_[i].mean() for i in bb], 2.5):+.3f}, {np.percentile([d_[i].mean() for i in bb], 97.5):+.3f}].",
               f"AUROC of H(p) for detecting expert disagreement (among disagreement and unanimous windows): mean {np.mean(aur):.3f} [{np.percentile([np.array(aur)[i].mean() for i in bb], 2.5):.3f}, {np.percentile([np.array(aur)[i].mean() for i in bb], 97.5):.3f}]. Secondary; does not gate code promotion."]
    md += ["", "## Verdict (pre-registered bars)", "", f"- 1A: " + (", ".join(f"{k} {'PASS' if v else 'no'}" for k, v in ladder.items()) or "not run"),
           "- 1B (FA4a or Arm 3 beats pretrained, higher AND CI above 0, on all-79 LOSO M0 valid FROC <= 0.25 or <= 0.50): " + (str([x[0] for x in pass_1b if x[0].endswith(("0.25", "0.5")) and x[1] > 0 and x[2] > 0]) or "none") + " passing",
           "- 1C: secondary, reported above"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
