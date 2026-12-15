#!/usr/bin/env python3
"""Pre-registered external validation on Siena Scalp EEG (PLAN-steadystate-siena-external-validation.md). Arm 3 (FA4a + concat38 [+ M0->M3 + B4]) against pretrained CBraMod (single window). Nothing is tuned here.

part 1 (all 14 patients, M0 only): (1a) LOSO global head on the other Siena patients, (1b) a global head fit on all CHB-MIT patients of the same encoder and feature form, each scoring every window of every Siena patient.
        event AUROC, window AUROC, valid FROC at <= 0.25 / <= 0.50 FA/h (60 s re-paged, ppf <= 5%), paired bootstrap over patients.
part 2 (patients with >= 4 events under the 06a split rule): the strict chronological M3 and M3 + B4 scores already built by 15d (`single` for the baseline, `concat38` for arm 3).
usage: python scripts/17_siena_eval.py --siena-pre D --siena-4a D --chb-pre D --chb-4a D --m3-pre D --m3-4a D --report out.md"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).parent
FOCUS_NOTE = ""


def lm(n, f):
    s = importlib.util.spec_from_file_location(n, H / f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m  # type: ignore[union-attr]


def cohort(bm, d: Path, form: str):
    sh, _ = bm.load_cohort(d); out = []
    for s in sh:
        o = np.argsort(s.timestamp_sec, kind="stable"); ts, y, ss, h = s.timestamp_sec[o], s.y[o], s.session_id[o], s.h_last[o].astype(np.float32)
        out.append({"id": s.subject_id, "ts": ts, "y": y, "X": h if form == "single" else d15.feature(h, ts, ss, "concat", 38)})
    return out


def fit_head(ref_X, ref_y, fit_head_fn):
    mu, sd = ref_X.mean(0), ref_X.std(0) + 1e-6
    Z = (ref_X - mu) / sd
    return mu, sd, fit_head_fn(Z, ref_y, 2)


def events_runs(ts, y):
    pos = np.where(y == 1)[0]; out = []
    if len(pos):
        a = 0
        for i in range(1, len(pos) + 1):
            if i == len(pos) or ts[pos[i]] - ts[pos[i - 1]] > 60.0:
                out.append(pos[a:i]); a = i
    return out


def event_auroc(ts, y, p):
    from scipy.stats import rankdata

    pos = np.array([p[ix].max() for ix in events_runs(ts, y)])
    neg_idx = np.where(y == 0)[0]; blk = np.floor(ts[neg_idx] / 60.0).astype(np.int64)
    neg = np.array([p[neg_idx[blk == b]].max() for b in np.unique(blk)])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg])); return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def window_auroc(y, p):
    from scipy.stats import rankdata

    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def m0_scores(bm, fit_global_head, siena: Path, chb: Path, form: str):
    S = cohort(bm, siena, form); C = cohort(bm, chb, form)
    res = {"loso": [], "chb": []}
    for i, tg in enumerate(S):
        oth = [S[j] for j in range(len(S)) if j != i]
        mu, sd, g = fit_head(np.concatenate([o["X"] for o in oth]), np.concatenate([o["y"] for o in oth]), fit_global_head)
        res["loso"].append({"id": tg["id"], "ts": tg["ts"], "y": tg["y"], "p": g.predict_proba((tg["X"] - mu) / sd)[:, 1]})
        print(f"[{form}] loso {tg['id']} done", flush=True)
    mu, sd, g = fit_head(np.concatenate([c["X"] for c in C]), np.concatenate([c["y"] for c in C]), fit_global_head)
    for tg in S:
        res["chb"].append({"id": tg["id"], "ts": tg["ts"], "y": tg["y"], "p": g.predict_proba((tg["X"] - mu) / sd)[:, 1]})
    print(f"[{form}] chb head done", flush=True)
    return res


def as_d(r):
    return {"id": r["id"], "ts_tst": r["ts"], "y_tst": r["y"], "single_m3_tst": r["p"].astype(np.float32), "window_sec": np.asarray(8.0)}


def main() -> None:
    global d15
    ap = argparse.ArgumentParser()
    for k in ("siena-pre", "siena-4a", "chb-pre", "chb-4a", "m3-pre", "m3-4a", "report"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--save-scores", type=Path, default=None)
    a = ap.parse_args(); p = lm("p13", "13_dense_persistence.py"); d15 = lm("d15", "15d_baseline_displacement.py"); bm = lm("bm", "02_run_benchmark.py")
    from steadystate import fit_global_head

    arms = {"pretrained": m0_scores(bm, fit_global_head, a.siena_pre, a.chb_pre, "single"), "arm3": m0_scores(bm, fit_global_head, a.siena_4a, a.chb_4a, "concat")}
    if a.save_scores:
        a.save_scores.mkdir(parents=True, exist_ok=True)
        for arm, R in arms.items():
            for mode, L in R.items():
                for r in L:
                    np.savez_compressed(a.save_scores / f"{arm}_{mode}_{r['id']}.npz", **r)
    ids = [r["id"] for r in arms["pretrained"]["loso"]]; n = len(ids)
    rng = np.random.default_rng(0); boot = [rng.integers(0, n, n) for _ in range(10000)]; allp = np.arange(n)
    md = ["## Siena external validation, part 1: all 14 patients, M0 only", "", f"Patients ({n}): {', '.join(ids)}. Seizure events per patient: " + ", ".join(f"{r['id']} {len(events_runs(r['ts'], r['y']))}" for r in arms['pretrained']['loso']) + ".", ""]
    verdict_a = []
    for mode, lab in (("loso", "(1a) LOSO M0 (head from the other 13 Siena patients)"), ("chb", "(1b) cross-hospital M0 (head from CHB-MIT)")):
        D = {arm: [as_d(r) for r in R[mode]] for arm, R in arms.items()}
        C = {arm: p.curves(d, 1, 1) for arm, d in D.items()}
        au = {arm: {"event": np.array([event_auroc(r["ts"], r["y"], r["p"]) for r in R[mode]]), "window": np.array([window_auroc(r["y"], r["p"]) for r in R[mode]])} for arm, R in arms.items()}
        md += [f"### {lab}", "", "| metric | pretrained CBraMod | Arm 3 | difference [paired 95% CI] |", "|---|---|---|---|"]
        for b in (0.25, 0.50):
            v0, v1 = p.stat(C["pretrained"], allp, b), p.stat(C["arm3"], allp, b)
            dd = [x for x in (p.stat(C["arm3"], i, b) - p.stat(C["pretrained"], i, b) for i in boot) if np.isfinite(x)]; lo, hi = np.percentile(dd, [2.5, 97.5])
            md.append(f"| valid FROC at <= {b:g} FA/h | {v0:.3f} | {v1:.3f} | {v1 - v0:+.3f} [{lo:+.3f}, {hi:+.3f}] |"); verdict_a.append((f"{mode} FROC<={b:g}", v1 - v0, lo))
        for k in ("event", "window"):
            x0, x1 = au["pretrained"][k], au["arm3"][k]; dd = np.array([np.nanmean((x1 - x0)[i]) for i in boot]); lo, hi = np.percentile(dd, [2.5, 97.5])
            md.append(f"| {k} AUROC (mean over patients) | {np.nanmean(x0):.3f} | {np.nanmean(x1):.3f} | {np.nanmean(x1 - x0):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
            if k == "event":
                verdict_a.append((f"{mode} event AUROC", float(np.nanmean(x1 - x0)), lo))
        md += ["", "Per patient (pretrained -> Arm 3): event AUROC / sensitivity and FA/h at tau 0.5", "", "| patient | event AUROC | M0 sensitivity | M0 FA/h |", "|---|---|---|---|"]
        j5 = int(np.argmin(np.abs(p.TAUS - 0.5)))
        for i, pid in enumerate(ids):
            md.append(f"| {pid} | {au['pretrained']['event'][i]:.2f} -> {au['arm3']['event'][i]:.2f} | {C['pretrained']['sens'][i, j5]:.2f} -> {C['arm3']['sens'][i, j5]:.2f} | {C['pretrained']['fa'][i, j5]:.2f} -> {C['arm3']['fa'][i, j5]:.2f} |")
        md.append("")
    # part 2
    ld = lambda d: [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(d.glob("*.npz"))]  # 13.load globs chb*.npz only
    B, A = ld(a.m3_pre), ld(a.m3_4a); cid = sorted({d["id"] for d in B} & {d["id"] for d in A}); B = [d for d in B if d["id"] in cid]; A = [d for d in A if d["id"] in cid]
    md += [f"## Part 2: patients with >= 4 seizure events (strict chronological M3 and M3 + B4), n = {len(cid)}: {', '.join(cid)}", ""]
    verdict_b = []
    if cid:
        m = len(cid); rng2 = np.random.default_rng(0); bt = [rng2.integers(0, m, m) for _ in range(10000)]; ap2 = np.arange(m); j5 = int(np.argmin(np.abs(p.TAUS - 0.5)))
        cb, ca = p.curves(B, 1, 1), p.curves(A, 1, 1); bb, ba = p.b4_curve(B, 1, 1), p.b4_curve(A, 1, 1)
        ci = lambda x: np.percentile([x[i].mean() for i in bt], [2.5, 97.5])
        md += ["### Valid FROC (M3)", "", "| budget | pretrained | Arm 3 | difference [paired 95% CI] |", "|---|---|---|---|"]
        for b in (0.25, 0.35, 0.50):
            v0, v1 = p.stat(cb, ap2, b), p.stat(ca, ap2, b); dd = [x for x in (p.stat(ca, i, b) - p.stat(cb, i, b) for i in bt) if np.isfinite(x)]
            lo, hi = (np.percentile(dd, [2.5, 97.5]) if dd else (float("nan"), float("nan")))
            md.append(f"| <= {b:g} FA/h | {v0:.3f} | {v1:.3f} | {v1 - v0:+.3f} [{lo:+.3f}, {hi:+.3f}] |"); verdict_b.append((f"M3 FROC<={b:g}", v1 - v0, lo))
        md += ["", "### Tau 0.5, paired over patients", "", "| operating point | metric | pretrained | Arm 3 | difference [95% CI] |", "|---|---|---|---|---|"]
        for lab, c0, c1 in (("M3", cb, ca), ("M3 + B4 (K=2)", bb, ba)):
            ds, df = c1["sens"][:, j5] - c0["sens"][:, j5], c1["fa"][:, j5] - c0["fa"][:, j5]
            md.append(f"| {lab} | sensitivity | {c0['sens'][:, j5].mean():.3f} | {c1['sens'][:, j5].mean():.3f} | {ds.mean():+.3f} [{ci(ds)[0]:+.3f}, {ci(ds)[1]:+.3f}] |")
            md.append(f"| {lab} | FA/h | {c0['fa'][:, j5].mean():.3f} | {c1['fa'][:, j5].mean():.3f} | {df.mean():+.3f} [{ci(df)[0]:+.3f}, {ci(df)[1]:+.3f}] |")
            md.append(f"| {lab} | worst-patient FA/h | {c0['fa'][:, j5].max():.2f} | {c1['fa'][:, j5].max():.2f} | |")
            verdict_b.append((f"{lab} sensitivity", ds.mean(), ci(ds)[0], df.mean(), ci(df)[1], float(c1["fa"][:, j5].max() <= c0["fa"][:, j5].max())))
        md += ["", "Per patient at tau 0.5 (pretrained -> Arm 3, sensitivity / FA per hour)", "", "| patient | M3 | M3 + B4 |", "|---|---|---|"]
        for i, pid in enumerate(cid):
            f = lambda c0, c1: f"{c0['sens'][i, j5]:.2f} / {c0['fa'][i, j5]:.2f} -> {c1['sens'][i, j5]:.2f} / {c1['fa'][i, j5]:.2f}"
            md.append(f"| {pid} | {f(cb, ca)} | {f(bb, ba)} |")
    pa = [v for v in verdict_a if v[1] > 0 and v[2] > 0]
    pb = [v for v in verdict_b if len(v) == 3 and v[1] > 0 and v[2] > 0]; pb += [v for v in verdict_b if len(v) == 6 and v[1] > 0 and v[2] > 0 and v[3] <= 0 and v[5] == 1.0]
    md += ["", "## Verdict against the pre-registered bar (beats = higher AND paired 95% CI excludes zero)", "", f"- (a) all-14 M0 cells passing: {[v[0] for v in pa] or 'none'}", f"- (b) >= 4-event cells passing: {[v[0] for v in pb] or 'none'}",
           f"- overall: **{'PASS' if pa or pb else 'FAIL: not shown on Siena (direction-only cells are in the tables)'}**"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
