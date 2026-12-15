#!/usr/bin/env python3
"""Part 2 of PLAN-steadystate-zero-train-fa-defense.md, stage 2: assemble the six verification scores from the per-view probabilities written by 15b and evaluate them with the locked machinery.

Scores (candidate windows = full-window M3 probability above the pre-filter on the select / test slice; every other window keeps its full-window probability):
  loco1     min(p_full, p_loco1)           loco2     min(p_full, p_loco2)
  split_min min(p_even, p_odd)             split_geo sqrt(p_even * p_odd)
  time_min  min(p_first4, p_last4)         combo     min(p_full, p_loco1, time_min)
A view that could not be computed (fewer than 4 channels) leaves the full-window probability.

Selection (strictly on the select slice): the pooled select valid FROC (predicted-positive fraction <= 5%) sensitivity at mean FA/h <= 0.25, as in 13_dense_persistence.py; ties go to the earlier name. All six are also reported on the test slice, descriptively, with the paired subject bootstrap
(10,000 resamples, common patients) against the baseline. Pass bar: the selected variant's valid-FROC sensitivity at <= 0.25 FA/h has a paired 95% CI above 0 over the baseline, OR at tau 0.5 the false alarms per hour of M3 or of M3 + B4 (K=2) fall with a paired CI entirely below 0
while the sensitivity difference's lower bound is >= -0.05.

usage: python scripts/15c_assemble_evaluate.py --part2-dir <15b output> --scores-dir <06a scores> --out-dir <assembled variant dirs> --report <md>"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

VARIANTS = ("loco1", "loco2", "split_min", "split_geo", "time_min", "combo")


def load_13():
    spec = importlib.util.spec_from_file_location("p13", Path(__file__).with_name("13_dense_persistence.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["p13"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def assemble(v: str, P: dict, sl: str, p_full: np.ndarray) -> np.ndarray:
    cand = P[f"{sl}_cand"]; out = p_full.astype(np.float64).copy()
    g = lambda name: P[f"{sl}_p_{name}"]
    pf = P[f"{sl}_p_full"]
    fix = lambda x: np.where(np.isfinite(x), x, pf)
    if v == "loco1":
        new = np.minimum(pf, fix(g("loco1")))
    elif v == "loco2":
        new = np.minimum(pf, fix(g("loco2")))
    elif v == "split_min":
        new = np.minimum(fix(g("even")), fix(g("odd")))
    elif v == "split_geo":
        new = np.sqrt(fix(g("even")) * fix(g("odd")))
    elif v == "time_min":
        new = np.minimum(fix(g("first4")), fix(g("last4")))
    else:
        new = np.minimum(np.minimum(pf, fix(g("loco1"))), np.minimum(fix(g("first4")), fix(g("last4"))))
    out[cand] = new
    return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part2-dir", type=Path, required=True); ap.add_argument("--scores-dir", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--skip-b4", action="store_true")
    a = ap.parse_args(); p = load_13()
    base = p.load(a.scores_dir); ids = sorted(d["id"] for d in base if (a.part2_dir / f"{d['id']}.npz").exists())
    base = [d for d in base if d["id"] in ids]
    P = {pid: dict(np.load(a.part2_dir / f"{pid}.npz", allow_pickle=False)) for pid in ids}
    arms: dict[str, list[dict]] = {"baseline": base}
    for v in VARIANTS:
        D = []
        for d in base:
            e = dict(d)
            for sl in ("sel", "tst"):
                e[f"single_m3_{sl}"] = assemble(v, P[d["id"]], sl, d[f"single_m3_{sl}"])
            D.append(e)
            vd = a.out_dir / v; vd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vd / f"{d['id']}.npz", **{k: x for k, x in e.items() if k != "id"})
        arms[v] = D
    # self-check numbers from 15b
    cos = [float(P[i]["selfcheck_cos"]) for i in ids if "selfcheck_cos" in P[i]]
    # ---- selection on the select slice
    def select_stat(D: list[dict], budget: float = 0.25) -> float:
        det = np.zeros(len(p.TAUS)); n_ev = 0.0; fa = np.zeros(len(p.TAUS)); ppf = np.zeros(len(p.TAUS)); n_win = 0.0; hrs = 0.0
        for d in D:
            sc, ts = d["single_m3_sel"], d["ts_sel"]
            for j, tau in enumerate(p.TAUS):
                pr = sc > tau; e = p.ev(d, "sel", pr); det[j] += e.detected; fa[j] += e.false_alarms; ppf[j] += pr.sum()
                if j == 0:
                    n_ev += e.n_events; hrs += e.hours; n_win += len(sc)
        s, f, q = det / max(n_ev, 1), fa / max(hrs, 1e-9), ppf / max(n_win, 1); ok = (q <= 0.05) & (f <= budget)
        return float(s[ok].max()) if ok.any() else float("nan")
    sel = {v: select_stat(arms[v]) for v in ("baseline", *VARIANTS)}
    feas = [(sel[v], -i, v) for i, v in enumerate(VARIANTS) if np.isfinite(sel[v])]
    chosen = max(feas)[2] if feas else VARIANTS[0]
    # ---- test slice
    cb = p.curves(arms["baseline"], 1, 1); cv = {v: p.curves(arms[v], 1, 1) for v in VARIANTS}
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]; allp = np.arange(len(ids))
    md = [f"## Part 2: test-time channel / sub-window verification, CBraMod ({len(ids)} patients)", "",
          f"Re-embedding self-check (full window vs stored embedding), cosine over {len(cos)} patients: min {min(cos):.7f}." if cos else "", "",
          "### Selection on the select slice (pooled valid-FROC sensitivity at mean FA/h <= 0.25)", "", "| variant | select sensitivity |", "|---|---|",
          *[f"| {v}{' (chosen)' if v == chosen else ''} | {sel[v]:.3f} |" for v in ("baseline", *VARIANTS)], "",
          "### Test slice, valid-FROC sensitivity (M3, mean FA/h budget), difference vs baseline with paired 95% CI", "",
          "| variant | <= 0.25 | diff [95% CI] | <= 0.35 | diff [95% CI] | <= 0.50 | diff [95% CI] |", "|---|---|---|---|---|---|---|"]
    cell = lambda c, b: (p.stat(c, allp, b), *np.percentile([p.stat(c, i, b) - p.stat(cb, i, b) for i in boot if np.isfinite(p.stat(c, i, b) - p.stat(cb, i, b))], [2.5, 97.5]))
    row = lambda name, c: "| " + name + " | " + " | ".join(f"{x[0]:.3f} | {x[0] - p.stat(cb, allp, b):+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]" for b, x in ((b, cell(c, b)) for b in (0.25, 0.35, 0.50))) + " |"
    md.append("| baseline | " + " | ".join(f"{p.stat(cb, allp, b):.3f} | |" for b in (0.25, 0.35, 0.50)) + " |")
    results = {}
    for v in VARIANTS:
        md.append(row(v + (" (chosen)" if v == chosen else ""), cv[v]))
    # ---- tau 0.5 operating point: M3 and M3 + B4 (K = 2), chosen variant
    j5 = int(np.argmin(np.abs(p.TAUS - 0.5)))
    pb = lambda c: (c["sens"][:, j5], c["fa"][:, j5])
    sb, fb_ = pb(cb); sc_, fc = pb(cv[chosen])
    ci = lambda x: np.percentile([x[i].mean() for i in boot], [2.5, 97.5])
    d_sens, d_fa = sc_ - sb, fc - fb_
    md += ["", f"### Chosen variant ({chosen}) at tau 0.5, M3 alone (paired over patients)", "", "| | baseline | chosen | difference [95% CI] |", "|---|---|---|---|",
           f"| event sensitivity | {sb.mean():.3f} | {sc_.mean():.3f} | {d_sens.mean():+.3f} [{ci(d_sens)[0]:+.3f}, {ci(d_sens)[1]:+.3f}] |", f"| false alarms / hour | {fb_.mean():.3f} | {fc.mean():.3f} | {d_fa.mean():+.3f} [{ci(d_fa)[0]:+.3f}, {ci(d_fa)[1]:+.3f}] |"]
    fa_pass_m3 = ci(d_fa)[1] < 0 and ci(d_sens)[0] >= -0.05
    fa_pass_b4 = False
    if not a.skip_b4:
        bb4, vb4 = p.b4_curve(arms["baseline"], 1, 1), p.b4_curve(arms[chosen], 1, 1)
        s0, f0 = pb(bb4); s1, f1 = pb(vb4); ds, df = s1 - s0, f1 - f0
        fa_pass_b4 = ci(df)[1] < 0 and ci(ds)[0] >= -0.05
        md += ["", f"### Chosen variant ({chosen}) at tau 0.5 with the B4 watchdog (K=2, fallback to M0)", "", "| | baseline | chosen | difference [95% CI] |", "|---|---|---|---|",
               f"| event sensitivity | {s0.mean():.3f} | {s1.mean():.3f} | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] |", f"| false alarms / hour (mean) | {f0.mean():.3f} | {f1.mean():.3f} | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] |",
               f"| false alarms / hour (worst patient) | {f0.max():.2f} | {f1.max():.2f} | |"]
    s25 = cell(cv[chosen], 0.25); pass_a = s25[1] > 0
    md += ["", "### Verdict against the pre-registered bar", "",
           f"- valid-FROC at <= 0.25 FA/h, paired 95% CI above 0 over the baseline ({p.stat(cb, allp, 0.25):.3f}): chosen {chosen} {s25[0]:.3f}, difference {s25[0] - p.stat(cb, allp, 0.25):+.3f} [{s25[1]:+.3f}, {s25[2]:+.3f}] -> **{'PASS' if pass_a else 'no'}**",
           f"- FA/h reduction at tau 0.5 with the paired CI below 0 and the sensitivity CI lower bound >= -0.05: M3 **{'PASS' if fa_pass_m3 else 'no'}**, M3 + B4 **{'PASS' if fa_pass_b4 else ('not run' if a.skip_b4 else 'no')}**",
           f"- overall: **{'PASS' if (pass_a or fa_pass_m3 or fa_pass_b4) else 'FAIL: documented negative result, nothing enters src/steadystate/'}**"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
