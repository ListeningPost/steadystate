#!/usr/bin/env python3
"""Track A1: strictly causal embedding-space averaging vs score-space smoothing (B1 2of2 / ema).

Stage 1 (slow): per patient, the SAME ladder as 06a (LOSO z-score, M0 / M1 / M2->M3 gate) on averaged embeddings h_bar instead of h. Averaging runs inside one contiguous recording only (windows <= 9 s apart);
the first windows of a recording average what exists (no look-back across a file gap, no future window). Reference subjects are averaged inside their own recordings with the same rule. Output keys match 06a:
`<fs>_<head>_<sel|tst>` so 06b-style analysis applies. Feature sets: avg2/avg3/avg4 (boxcar over the last k windows), ewma0.5 / ewma0.7 (h_bar_t = (1-a) h_bar_{t-1} + a h_t).
Stage 2 (--analyze): pre-registered selection on SELECT slices only (highest pooled select sensitivity among variants whose pooled select FA/h <= the single-window baseline's, tau 0.5, M3), then test-slice comparison with paired
subject bootstrap (10,000 resamples), 60 s re-paged alarms. The baseline scores come from the existing 06a run (--baseline-dir)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
from steadystate.splits import SkipSubject, split_subject


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


FS = ("avg2", "avg3", "avg4", "ewma0.5", "ewma0.7")


def avg_features(h: np.ndarray, ts: np.ndarray, fs: str, seg_start) -> np.ndarray:
    ss = seg_start(ts); n = len(h); t = np.arange(n)
    if fs.startswith("avg"):
        k = int(fs[3:]); c = np.concatenate([np.zeros((1, h.shape[1]), np.float64), np.cumsum(h, 0, dtype=np.float64)])
        lo = np.maximum(t - k + 1, ss)
        return ((c[t + 1] - c[lo]) / (t + 1 - lo)[:, None]).astype(np.float32)
    a = float(fs[4:]); out = np.empty_like(h)
    for i in range(n):
        out[i] = h[i] if ss[i] == i else (1 - a) * out[i - 1] + a * h[i]
    return out


def stage1(a) -> None:
    l6a = _load("l6a", "06a_fit_scores.py"); bm = l6a.load_bm()
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        ts, y, h = s.timestamp_sec[o], s.y[o], s.h_last[o].astype(np.float32)
        keep = (y == 1) | (np.arange(len(y)) % a.ref_stride == 0)
        S.append({"id": s.subject_id, "ts": ts, "y": y, "h": h, "ref": {f: avg_features(h, ts, f, l6a.seg_start)[keep] for f in a.feature_sets}, "y_ref": y[keep]})
    for i, tg in enumerate(S):
        out_path = a.out_dir / f"{tg['id']}.npz"
        if out_path.exists() or (a.patients and tg["id"] not in a.patients):
            continue
        try:
            sp = split_subject("events", tg["ts"], tg["y"], np.zeros(len(tg["y"]), int), 1, None)
        except SkipSubject as why:
            print(f"[skip] {tg['id']}: {why}", flush=True); continue
        res = {"ts_sel": tg["ts"][sp.select], "y_sel": tg["y"][sp.select], "ts_tst": tg["ts"][sp.test], "y_tst": tg["y"][sp.test], "ts_cer": tg["ts"][sp.certify], "y_cer": tg["y"][sp.certify], "window_sec": np.asarray(float(manifest.get("window_sec", 8.0)))}
        others = [j for j in range(len(S)) if j != i]
        y_ref = np.concatenate([S[j]["y_ref"] for j in others])
        for fs in a.feature_sets:
            ref = np.concatenate([S[j]["ref"][fs] for j in others])
            mu, sd = ref.mean(0), ref.std(0) + 1e-6
            ref -= mu; ref /= sd
            X = (avg_features(tg["h"], tg["ts"], fs, l6a.seg_start) - mu) / sd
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
                    res[f"{fs}_{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
            res[f"{fs}_gate_passed"] = np.asarray(int(cert.passed)); del X
        np.savez_compressed(out_path, **res)
        print(f"[done] {tg['id']} gates {[int(res[f'{f}_gate_passed']) for f in a.feature_sets]}", flush=True)


def analyze(a) -> None:
    lv = _load("lv", "06b_levers.py"); lv.ALARM_MODE = "repaged"
    D = []
    for f in sorted(a.out_dir.glob("chb*.npz")):
        v = dict(np.load(f, allow_pickle=False)); b = dict(np.load(a.baseline_dir / f.name, allow_pickle=False))
        assert np.array_equal(v["ts_tst"], b["ts_tst"]) and np.array_equal(v["ts_sel"], b["ts_sel"]), f"split mismatch {f.name}"
        v.update({k: x for k, x in b.items() if k.startswith("single_")}); v["id"] = f.stem; D.append(v)
    ids = [d["id"] for d in D]; md = [f"## A1 {a.name}: {len(D)} patients ({', '.join(ids)})\n"]

    def pool(sl, fs, head, kind):
        ms = [lv.ev(d, sl, lv.postproc(d[f"{fs}_{head}_{sl}"], d[f"ts_{sl}"], kind, 0.5)) for d in D]
        return sum(m.detected for m in ms) / max(sum(m.n_events for m in ms), 1), float(np.mean([m.fa_per_hour for m in ms]))

    def per(sl, fs, head, kind, k=None):
        out = []
        for d in D:
            p = lv.postproc(d[f"{fs}_{head}_{sl}"], d[f"ts_{sl}"], kind, 0.5)
            if k:
                p, _ = lv.watchdog(p, lv.postproc(d[f"{fs}_m0_{sl}"], d[f"ts_{sl}"], kind, 0.5), d[f"ts_{sl}"], k)
            m = lv.ev(d, sl, p); out.append((m.sensitivity, m.fa_per_hour))
        o = np.array(out); return o[:, 0], o[:, 1]

    sets = [("single", "none")] + [(f, "none") for f in FS]
    md.append("**Selection (SELECT slices pooled, M3, tau 0.5, no post-processing):**\n\n| features | select event sens | select FA/h |\n|---|---|---|")
    sel = {(f, k): pool("sel", f, "m3", k) for f, k in sets}
    md += [f"| {f} | {sel[(f, k)][0]:.3f} | {sel[(f, k)][1]:.3f} |" for f, k in sets]
    base = sel[("single", "none")]
    ok = [f for f in FS if sel[(f, "none")][1] <= base[1]]
    chosen = max(ok, key=lambda f: sel[(f, "none")][0]) if ok else None
    md.append(f"\nPre-registered rule (highest select sens among variants with select FA/h <= baseline {base[1]:.3f}): **{chosen or 'none qualifies'}**.\n")
    rows = {"single M3 (baseline)": per("tst", "single", "m3", "none"), "single M3 + B1 2of2": per("tst", "single", "m3", "2of2"), "single M3 + B1 ema": per("tst", "single", "m3", "ema"), "single M0": per("tst", "single", "m0", "none")}
    for f in FS:
        rows[f"{f} M3"] = per("tst", f, "m3", "none"); rows[f"{f} M0"] = per("tst", f, "m0", "none")
    if chosen:
        rows[f"{chosen} M3 + B4 K=2"] = per("tst", chosen, "m3", "none", 2)
    rows["single M3 + B4 K=2"] = per("tst", "single", "m3", "none", 2)
    md.append("**Test slices (mean over patients; sens, FA/h mean, FA/h max):**\n\n| arm | event sens | FA/h mean | FA/h max (patient) |\n|---|---|---|---|")
    for n, (s, f) in rows.items():
        md.append(f"| {n} | {s.mean():.3f} | {f.mean():.2f} | {f.max():.2f} ({ids[int(np.argmax(f))]}) |")
    md.append("\n**Paired subject bootstrap, 10,000 resamples, 95% CI of (arm - comparator):**\n\n| arm vs comparator | d sens | d FA/h mean |\n|---|---|---|")
    comps = ["single M3 (baseline)", "single M3 + B1 2of2", "single M3 + B1 ema"]
    arms = [f"{f} M3" for f in FS]
    for arm in arms:
        for c in comps:
            b = lv.boot(rows[arm][0], rows[c][0], rows[arm][1], rows[c][1], n=10000)
            md.append(f"| {arm} vs {c} | {lv.fmt(b['sens'])} | {lv.fmt(b['fa_mean'])} |")
    md.append("\n(`avg`/`ewma` arms all shown for transparency; only the pre-registered choice counts as the pass/fail result.)")
    # matched operating point: per patient, a LOO-pooled tau chosen on the OTHER patients' SELECT slices (highest pooled sens with pooled FA/h <= target, ties -> lowest tau; none feasible -> highest tau), then scored on TEST
    curves: dict = {}

    def curve(fs, kind, j):
        key = (fs, kind, j)
        if key not in curves:
            d = D[j]; ms = [lv.ev(d, "sel", lv.postproc(d[f"{fs}_m3_sel"], d["ts_sel"], kind, tau)) for tau in lv.TAUS]
            curves[key] = (np.array([m.detected for m in ms], float), float(ms[0].n_events), np.array([m.false_alarms for m in ms], float), float(ms[0].hours))
        return curves[key]

    def loo_tau(i, fs, kind, target):
        js = [j for j in range(len(D)) if j != i]
        det = sum(curve(fs, kind, j)[0] for j in js); n_ev = sum(curve(fs, kind, j)[1] for j in js); fa = sum(curve(fs, kind, j)[2] for j in js); hrs = sum(curve(fs, kind, j)[3] for j in js)
        feas = np.where(fa / hrs <= target)[0]
        if len(feas) == 0:
            return float(lv.TAUS[-1])
        sens = det[feas] / max(n_ev, 1.0)
        return float(lv.TAUS[feas[sens == sens.max()].min()])

    def b3(fs, kind, target):
        o = []
        for i, d in enumerate(D):
            m = lv.ev(d, "tst", lv.postproc(d[f"{fs}_m3_tst"], d["ts_tst"], kind, loo_tau(i, fs, kind, target))); o.append((m.sensitivity, m.fa_per_hour))
        o = np.array(o); return o[:, 0], o[:, 1]

    for target in (0.25, 0.10):
        md.append(f"\n**Matched operating point, target {target:.2f} FA/h (LOO-pooled tau from SELECT slices, M3, test):**\n\n| arm | event sens | FA/h mean | FA/h max (patient) |\n|---|---|---|---|")
        b3r = {"single": b3("single", "none", target), "single + 2of2": b3("single", "2of2", target), "single + ema": b3("single", "ema", target)}
        for f in FS:
            b3r[f] = b3(f, "none", target)
        for n, (sv, fv) in b3r.items():
            md.append(f"| {n} | {sv.mean():.3f} | {fv.mean():.2f} | {fv.max():.2f} ({ids[int(np.argmax(fv))]}) |")
        md.append(f"\nPaired subject bootstrap 95% CI (arm - comparator), target {target:.2f}:\n\n| arm vs comparator | d sens | d FA/h mean | d FA/h max |\n|---|---|---|---|")
        for f in FS:
            for c in ("single", "single + 2of2", "single + ema"):
                b = lv.boot(b3r[f][0], b3r[c][0], b3r[f][1], b3r[c][1], n=10000)
                md.append(f"| {f} vs {c} | {lv.fmt(b['sens'])} | {lv.fmt(b['fa_mean'])} | {lv.fmt(b['fa_max'])} |")
    # chb06 and the froc at <=0.25 FA/h (descriptive)
    i6 = ids.index("chb06") if "chb06" in ids else None
    if i6 is not None:
        md.append("\nchb06 (sens / FA/h): " + "; ".join(f"{n} {s[i6]:.2f} / {f[i6]:.2f}" for n, (s, f) in rows.items()))
    zs = lv.TAUS
    md.append("\n**FROC at mean FA/h <= 0.25 (test, M3, tau grid; reported, never used to choose):**\n\n| features | best mean event sens | at tau | FA/h mean |\n|---|---|---|---|")
    for f, k in sets:
        best = (0.0, None, None)
        for tau in zs:
            ms = [lv.ev(d, "tst", lv.postproc(d[f"{f}_m3_tst"], d["ts_tst"], k, tau)) for d in D]
            fa = float(np.mean([m.fa_per_hour for m in ms])); s = float(np.mean([m.sensitivity for m in ms]))
            if fa <= 0.25 and s > best[0]:
                best = (s, tau, fa)
        md.append(f"| {f} | {best[0]:.3f} | {best[1] if best[1] is None else round(best[1], 3)} | {best[2] if best[2] is None else round(best[2], 2)} |")
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-stride", type=int, default=4); ap.add_argument("--feature-sets", nargs="+", default=list(FS)); ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--analyze", action="store_true"); ap.add_argument("--baseline-dir", type=Path); ap.add_argument("--report", type=Path); ap.add_argument("--name", default="")
    a = ap.parse_args()
    analyze(a) if a.analyze else stage1(a)


if __name__ == "__main__":
    main()
