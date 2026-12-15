#!/usr/bin/env python3
"""Part 5 of PLAN-steadystate-zero-train-fa-defense.md: causal local-baseline displacement of the cached window embeddings. No neural training, no re-extraction.

Within each contiguous recording (reset when session_id changes or the gap between windows exceeds 9 s, the 06a rule: windows are 8 s apart) a lagged causal baseline is the mean of the earlier windows
    b_t = mean(h[max(0, t - W - G) : max(0, t - G)])      (indices inside the recording, G = 2 windows = 16 s so a seizure's own onset does not enter its baseline, W in {38, 112} windows = 5 / 15 min)
and the displacement is  delta_t = h_t - b_t  (zero when fewer than 2 past windows exist). Two representations go through the UNCHANGED 06a pipeline (z-score from the other patients on the transformed features, global head, anchored patch, primary gate, M0 / M1 / M3 scores):
    delta   x_t = h_t - b_t                  (D dims)
    concat  x_t = [h_t, h_t - b_t]           (2D dims)
The pooled single-window baseline is the existing 06a `single` run (reference stride 1). Four (form, W) sets per encoder; the one reported as chosen is picked strictly on the select slices (pooled valid FROC sensitivity at mean FA/h <= 0.25, ties to the smaller W then to delta), all four are reported on test.

  build:     python scripts/15d_baseline_displacement.py build --embeddings-dir <cached shards> --out-dir <dir> [--sets delta38 delta112 concat38 concat112] [--patients chb01 ...] [--check-against <06a scores>]
  evaluate:  python scripts/15d_baseline_displacement.py evaluate --baseline-scores <06a single scores> --sets-dir <dir with one sub-dir per set> --name CBraMod --report <md>"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

G, GAP = 2, 9.0
SETS = {"delta38": ("delta", 38), "delta112": ("delta", 112), "concat38": ("concat", 38), "concat112": ("concat", 112)}
FOCUS = ("chb24", "chb04", "chb06")


def load_mod(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def displacement(h: np.ndarray, ts: np.ndarray, sess: np.ndarray, W: int) -> np.ndarray:
    """h_t - b_t for time-ordered windows of one patient (float64 accumulation, float32 result)"""
    n = len(ts); new = np.r_[True, (sess[1:] != sess[:-1]) | (np.diff(ts) > GAP)]
    seg0 = np.maximum.accumulate(np.where(new, np.arange(n), 0)); loc = np.arange(n) - seg0
    lo = seg0 + np.maximum(0, loc - W - G); hi = seg0 + np.maximum(0, loc - G); cnt = hi - lo
    c = np.concatenate([np.zeros((1, h.shape[1])), np.cumsum(h.astype(np.float64), axis=0)])
    b = (c[hi] - c[lo]) / np.maximum(cnt, 1)[:, None]
    d = h.astype(np.float64) - b; d[cnt < 2] = 0.0
    return d.astype(np.float32)


def feature(h: np.ndarray, ts: np.ndarray, sess: np.ndarray, form: str, W: int) -> np.ndarray:
    d = displacement(h, ts, sess, W)
    return d if form == "delta" else np.concatenate([h.astype(np.float32), d], axis=1)


def build(a) -> None:
    from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
    from steadystate.splits import SkipSubject, split_subject

    bm = load_mod("bm", "02_run_benchmark.py")
    shards, _ = bm.load_cohort(a.embeddings_dir)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    P = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        P.append({"id": s.subject_id, "ts": s.timestamp_sec[o], "y": s.y[o], "sess": s.session_id[o], "h": s.h_last[o].astype(np.float32)})
    for name in a.sets:
        form, W = SETS[name] if name != "single" else ("single", 0)
        out = a.out_dir / name; out.mkdir(parents=True, exist_ok=True)
        F = [p["h"] if name == "single" else feature(p["h"], p["ts"], p["sess"], form, W) for p in P]
        for i, tg in enumerate(P):
            path = out / f"{tg['id']}.npz"
            if path.exists() or (a.patients and tg["id"] not in a.patients):
                continue
            try:
                sp = split_subject("events", tg["ts"], tg["y"], np.zeros(len(tg["y"]), int), 1, None)
            except SkipSubject as why:
                print(f"[{name}] [skip] {tg['id']}: {why}", flush=True); continue
            res = {"ts_sel": tg["ts"][sp.select], "y_sel": tg["y"][sp.select], "ts_tst": tg["ts"][sp.test], "y_tst": tg["y"][sp.test], "ts_cer": tg["ts"][sp.certify], "y_cer": tg["y"][sp.certify], "window_sec": np.asarray(float(bm.load_cohort.__globals__.get("WINDOW_SEC", 8.0)))}
            others = [j for j in range(len(P)) if j != i]
            y_ref = np.concatenate([P[j]["y"][(P[j]["y"] == 1) | (np.arange(len(P[j]["y"])) % a.ref_stride == 0)] for j in others])
            ref = np.concatenate([F[j][(P[j]["y"] == 1) | (np.arange(len(P[j]["y"])) % a.ref_stride == 0)] for j in others])
            mu, sd = ref.mean(0), ref.std(0) + 1e-6
            ref -= mu; ref /= sd
            X = (F[i] - mu) / sd
            glob = fit_global_head(ref, y_ref, 2); anchor = compute_anchor_stats(ref); del ref
            s_fit, s_sel, s_cer, s_tst = (glob.logits(X[ix]) for ix in (sp.fit, sp.select, sp.certify, sp.test))
            p0 = {k: glob.predict_proba(X[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
            m1 = fit_naive_probe(s_fit, X[sp.fit], tg["y"][sp.fit], 2)
            p1 = {"sel": m1.predict_proba(s_sel, X[sp.select]), "tst": m1.predict_proba(s_tst, X[sp.test])}
            m2 = fit_anchored_patch(s_fit, X[sp.fit], tg["y"][sp.fit], 2, anchor=anchor, s_base_val=s_sel, h_val=X[sp.select], y_val=tg["y"][sp.select], critical_classes=(1,))
            p2 = {"sel": m2.predict_proba(s_sel, X[sp.select]), "cer": m2.predict_proba(s_cer, X[sp.certify]), "tst": m2.predict_proba(s_tst, X[sp.test])}
            cert = certify_patch(p0["cer"], p2["cer"], tg["y"][sp.certify], 2, ["non_seizure", "seizure"], policy)
            p3 = p2 if cert.passed else p0
            for head, pp in (("m0", p0), ("m1", p1), ("m3", p3)):
                for sl in ("sel", "tst"):
                    res[f"single_{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
            res["single_gate_passed"] = np.asarray(int(cert.passed))
            if a.check_against and (a.check_against / f"{tg['id']}.npz").exists() and name == "single":
                b = np.load(a.check_against / f"{tg['id']}.npz"); print(f"[single] check {tg['id']}: max |p - saved| = {float(np.abs(res['single_m3_tst'] - b['single_m3_tst']).max()):.2e}", flush=True)
            np.savez_compressed(path, **res); del X
            print(f"[{name}] [done] {tg['id']} gate {int(cert.passed)} test windows {len(sp.test)}", flush=True)
        del F


def evaluate(a) -> None:
    p = load_mod("p13", "13_dense_persistence.py")
    base = p.load(a.baseline_scores); sets = {n: p.load(a.sets_dir / n) for n in SETS if (a.sets_dir / n).exists()}
    ids = sorted(set.intersection({d["id"] for d in base}, *({d["id"] for d in D} for D in sets.values())))
    base = [d for d in base if d["id"] in ids]; sets = {n: [d for d in D if d["id"] in ids] for n, D in sets.items()}
    cb = p.curves(base, 1, 1); cs = {n: p.curves(D, 1, 1) for n, D in sets.items()}
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]; allp = np.arange(len(ids))

    def sel_stat(D, budget=0.25):
        det = np.zeros(len(p.TAUS)); n_ev = 0.0; fa = np.zeros(len(p.TAUS)); ppf = np.zeros(len(p.TAUS)); n_win = 0.0; hrs = 0.0
        for d in D:
            sc = d["single_m3_sel"]
            for j, tau in enumerate(p.TAUS):
                pr = sc > tau; e = p.ev(d, "sel", pr); det[j] += e.detected; fa[j] += e.false_alarms; ppf[j] += pr.sum()
                if j == 0:
                    n_ev += e.n_events; hrs += e.hours; n_win += len(sc)
        s, f, q = det / max(n_ev, 1), fa / max(hrs, 1e-9), ppf / max(n_win, 1); ok = (q <= 0.05) & (f <= budget)
        return float(s[ok].max()) if ok.any() else float("nan")

    sel = {n: sel_stat(D) for n, D in sets.items()}; order = [n for n in ("delta38", "delta112", "concat38", "concat112") if n in sets]
    feas = [(sel[n], -i, n) for i, n in enumerate(order) if np.isfinite(sel[n])]; chosen = max(feas)[2] if feas else order[0]
    cell = lambda c, b: (p.stat(c, allp, b), *np.percentile([x for x in (p.stat(c, i, b) - p.stat(cb, i, b) for i in boot) if np.isfinite(x)], [2.5, 97.5]))
    md = [f"## Part 5: causal local-baseline displacement, {a.name} ({len(ids)} patients)", "", "### Selection on the select slice (pooled valid-FROC sensitivity at mean FA/h <= 0.25)", "", "| set | select sensitivity |", "|---|---|",
          *[f"| {n}{' (chosen)' if n == chosen else ''} | {sel[n]:.3f} |" for n in order], "", "### Test slice, valid-FROC sensitivity (M3), difference vs the single-window baseline with paired 95% CI", "",
          "| set | <= 0.25 | diff [95% CI] | <= 0.35 | diff [95% CI] | <= 0.50 | diff [95% CI] |", "|---|---|---|---|---|---|---|", "| single-window baseline | " + " | ".join(f"{p.stat(cb, allp, b):.3f} | |" for b in (0.25, 0.35, 0.50)) + " |"]
    for n in order:
        cells = [(b, cell(cs[n], b)) for b in (0.25, 0.35, 0.50)]
        md.append(f"| {n}{' (chosen)' if n == chosen else ''} | " + " | ".join(f"{x[0]:.3f} | {x[0] - p.stat(cb, allp, b):+.3f} [{x[1]:+.3f}, {x[2]:+.3f}] |" for b, x in cells).rstrip(" |") + " |")
    j5 = int(np.argmin(np.abs(p.TAUS - 0.5))); ci = lambda x: np.percentile([x[i].mean() for i in boot], [2.5, 97.5])
    bb4, vb4 = p.b4_curve(base, 1, 1), p.b4_curve(sets[chosen], 1, 1)
    md += ["", f"### Chosen set ({chosen}) at tau 0.5, paired over patients", "", "| operating point | metric | baseline | chosen | difference [95% CI] |", "|---|---|---|---|---|"]
    ok_fa = {}
    for lab, c0, c1 in (("M3", cb, cs[chosen]), ("M3 + B4 (K=2)", bb4, vb4)):
        ds, df = c1["sens"][:, j5] - c0["sens"][:, j5], c1["fa"][:, j5] - c0["fa"][:, j5]
        md.append(f"| {lab} | event sensitivity | {c0['sens'][:, j5].mean():.3f} | {c1['sens'][:, j5].mean():.3f} | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] |")
        md.append(f"| {lab} | false alarms / hour | {c0['fa'][:, j5].mean():.3f} | {c1['fa'][:, j5].mean():.3f} | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] |")
        ok_fa[lab] = ci(df)[1] < 0 and ci(ds)[0] >= -0.05
    md += ["", f"### The three named patients, tau 0.5 (sensitivity / FA per hour; baseline -> chosen)", "", "| patient | M3 | M3 + B4 |", "|---|---|---|"]
    for pid in FOCUS:
        if pid in ids:
            i = ids.index(pid); f = lambda c0, c1: f"{c0['sens'][i, j5]:.2f} / {c0['fa'][i, j5]:.2f} -> {c1['sens'][i, j5]:.2f} / {c1['fa'][i, j5]:.2f}"
            md.append(f"| {pid} | {f(cb, cs[chosen])} | {f(bb4, vb4)} |")
        else:
            md.append(f"| {pid} | not scored for this encoder (fewer than 4 seizures or excluded) | |")
    r = cell(cs[chosen], 0.25); pa = r[1] > 0
    md += ["", "### Verdict against the pre-registered bar", "", f"- valid-FROC at <= 0.25 FA/h with the paired CI above 0 over the single-window baseline ({p.stat(cb, allp, 0.25):.3f}): {chosen} {r[0]:.3f}, difference {r[0] - p.stat(cb, allp, 0.25):+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] -> **{'PASS' if pa else 'no'}**",
           f"- FA/h reduction at tau 0.5 with the paired CI below 0 and the sensitivity CI lower bound >= -0.05: " + ", ".join(f"{k} **{'PASS' if v else 'no'}**" for k, v in ok_fa.items()),
           f"- overall: **{'PASS' if (pa or any(ok_fa.values())) else 'FAIL: documented negative result'}**"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--embeddings-dir", type=Path, required=True); b.add_argument("--out-dir", type=Path, required=True); b.add_argument("--sets", nargs="+", default=list(SETS), choices=[*SETS, "single"])
    b.add_argument("--patients", nargs="*", default=None); b.add_argument("--ref-stride", type=int, default=1); b.add_argument("--check-against", type=Path, default=None)
    e = sub.add_parser("evaluate"); e.add_argument("--baseline-scores", type=Path, required=True); e.add_argument("--sets-dir", type=Path, required=True); e.add_argument("--name", default=""); e.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else evaluate(a)


if __name__ == "__main__":
    main()
