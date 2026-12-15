#!/usr/bin/env python3
"""LOCKED evaluation of CBraMod-LeJEPA v2 (v2.2) against pretrained CBraMod and FA4a (PLAN-steadystate-helsinki-and-lejepa-v2.md section 2.3). Nothing is tuned here; every function it uses is the existing locked one
(13_dense_persistence.py curves / stat / b4_curve, 17_siena_eval.py m0_scores / AUROC, 15d_baseline_displacement.py feature builder, 18a_helsinki_eval.py curve conventions for seizure-free neonates).

  m0    : LOSO M0 scores (and the CHB-trained head scoring Siena / Helsinki) for every arm and both feature forms -> E/m0/*.pkl
  eval  : reads E/m3/<cohort>/<arm>/<form>/ (15d build output) and E/m0, writes E/eval_tables.md and E/eval_results.json

Arms: pre (pretrained CBraMod), a4 (FA4a), v2. Forms: single (h_t) and concat38 ([h_t, h_t - b_t], W = 38, G = 2).
Statistics: paired subject bootstrap, 10,000 resamples, 95% percentile CI (rng seed 0 per subset). "Beats" = higher point estimate AND paired 95% CI excluding zero.
Primary bar comparison: v2 versus pretrained at the SAME feature form (single-window is the headline reading, concat38 is reported as the second reading); v2-concat38 versus pretrained-single is reported descriptively (Arm-3 style)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).parent
D = Path.home() / "steadystate-data"
E = D / "lejepa_v2" / "eval"
EMB = {
    "chb": {"pre": D / "embeddings/cbramod/chb-mit", "a4": D / "fa4_stage4a/embeddings/cbramod-lejepa4a/chb-mit", "v2": D / "lejepa_v2/emb/chb-mit"},
    "siena": {"pre": D / "siena/emb/pre/siena", "a4": D / "siena/emb/a4/siena", "v2": D / "lejepa_v2/emb/siena"},
    "helsinki": {"pre": D / "helsinki/emb/pre/cbramod/helsinki", "a4": D / "helsinki/emb/a4/cbramod/helsinki", "v2": D / "lejepa_v2/emb/helsinki"},
}
ARMS = ("pre", "a4", "v2")
FORMS = (("single", "single"), ("concat", "concat38"))  # (m0 form, m3 dir)
NAME = {"pre": "pretrained", "a4": "FA4a", "v2": "v2"}
NB = 10000


def lm(n, f):
    s = importlib.util.spec_from_file_location(n, H / f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m  # type: ignore[union-attr]


def stage_m0(a):
    p = lm("p13", "13_dense_persistence.py"); d15 = lm("d15", "15d_baseline_displacement.py"); bm = lm("bm", "02_run_benchmark.py"); s17 = lm("s17", "17_siena_eval.py"); s17.d15 = d15
    from steadystate import fit_global_head
    (E / "m0").mkdir(parents=True, exist_ok=True)
    for coh in a.cohorts:
        for arm in a.arms:
            for form, _ in FORMS:
                out = E / "m0" / f"{coh}_{arm}_{form}.pkl"
                if out.exists():
                    continue
                print(f"[m0] {coh} {arm} {form}", flush=True)
                R = s17.m0_scores(bm, fit_global_head, EMB[coh][arm], EMB["chb"][arm], form)
                pickle.dump(R, open(out, "wb"))


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------
def ci_of(vals):
    v = [x for x in vals if np.isfinite(x)]
    return (float("nan"), float("nan")) if not v else tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def fmt(v, lo=None, hi=None, sign=False):
    if lo is None:
        return f"{v:+.3f}" if sign else f"{v:.3f}"
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


class Stat:
    """nan-aware curves/stat (18a conventions: seizure-free neonates have nan sensitivity and are skipped in the mean, but count in the FA/h denominator when included in the pool)."""

    def __init__(self, p):
        self.p = p; self.TA = p.TAUS; self.j5 = int(np.argmin(np.abs(self.TA - 0.5)))

    def curves(self, D):
        p = self.p; TA = self.TA
        sens = np.full((len(D), len(TA)), np.nan); fa = np.zeros((len(D), len(TA))); ppf = np.zeros_like(fa)
        for i, d in enumerate(D):
            sc = d["single_m3_tst"]
            for j, tau in enumerate(TA):
                pr = sc > tau; e = p.ev(d, "tst", pr); sens[i, j] = e.sensitivity; fa[i, j] = e.fa_per_hour; ppf[i, j] = pr.mean()
        return {"sens": sens, "fa": fa, "ppf": ppf}

    def stat(self, c, idx, b):
        TA = self.TA
        s = np.nanmean(c["sens"][idx], axis=0) if np.isfinite(c["sens"][idx]).any() else np.full(len(TA), np.nan)
        f, q = c["fa"][idx].mean(0), c["ppf"][idx].mean(0)
        ok = (q <= 0.05) & (f <= b) & np.isfinite(s)
        return float(s[ok].max()) if ok.any() else float("nan")


def froc_cells(S, C, arm_pairs, idx_pool, budgets=(0.25, 0.35, 0.50), nb=NB, seed=0):
    """C: name -> curves. arm_pairs: list of (name, base_name). returns {name: {b: (value, base_value, diff, lo, hi)}} (pooled over idx_pool, paired subject bootstrap within the pool)"""
    rng = np.random.default_rng(seed); n = len(idx_pool); boots = [idx_pool[rng.integers(0, n, n)] for _ in range(nb)]; res = {}
    for name, base in arm_pairs:
        res[(name, base)] = {}
        for b in budgets:
            v1, v0 = S.stat(C[name], idx_pool, b), S.stat(C[base], idx_pool, b)
            lo, hi = ci_of([S.stat(C[name], bt, b) - S.stat(C[base], bt, b) for bt in boots])
            res[(name, base)][b] = (v1, v0, v1 - v0, lo, hi)
    return res


def tau5_cells(S, C, Bc, arm_pairs, nb=NB, seed=0):
    """paired over patients at tau 0.5: M3 and M3+B4 sensitivity / FA/h with diffs and CIs; worst-patient FA/h"""
    j5 = S.j5; n = next(iter(C.values()))["sens"].shape[0]; rng = np.random.default_rng(seed); boots = [rng.integers(0, n, n) for _ in range(nb)]; res = {}
    for name, base in arm_pairs:
        r = {}
        for lab, cc in (("M3", C), ("M3+B4", Bc)):
            for k in ("sens", "fa"):
                x1, x0 = cc[name][k][:, j5], cc[base][k][:, j5]; dd = x1 - x0
                lo, hi = ci_of([np.nanmean(dd[bt]) for bt in boots])
                r[(lab, k)] = (float(np.nanmean(x1)), float(np.nanmean(x0)), float(np.nanmean(dd)), lo, hi)
            r[(lab, "worst")] = (float(cc[name]["fa"][:, j5].max()), float(cc[base]["fa"][:, j5].max()))
        res[(name, base)] = r
    return res


def b4_pass(r):
    s = r[("M3+B4", "sens")]; f = r[("M3+B4", "fa")]; w = r[("M3+B4", "worst")]
    return bool(s[2] > 0 and s[3] > 0 and f[0] <= f[1] and w[0] <= w[1])


def stage_eval(a):
    p = lm("p13", "13_dense_persistence.py"); d15 = lm("d15", "15d_baseline_displacement.py"); s17 = lm("s17", "17_siena_eval.py"); s17.d15 = d15
    S = Stat(p); md = []; R = {}; verdict_cells = {c: {f: [] for f, _ in FORMS} for c in ("chb", "siena", "helsinki")}
    ld = lambda d: [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(d.glob("*.npz"))]
    key = lambda arm, form: f"{arm}/{form}"
    # ---------------------------------------------------------------- M3 on the scorable patients
    for coh, lab in (("chb", "CHB-MIT"), ("siena", "Siena (>= 4 events)"), ("helsinki", "Helsinki (scorable neonates)")):
        M = {key(arm, f3): ld(E / "m3" / coh / arm / f3) for arm in ARMS for _, f3 in FORMS}
        ids = sorted(set.intersection(*({d["id"] for d in v} for v in M.values()))); n = len(ids)
        M = {k: [d for d in v if d["id"] in ids] for k, v in M.items()}
        C = {k: S.curves(v) for k, v in M.items()}; Bc = {k: p.b4_curve(v, 1, 1) for k, v in M.items()}
        for k in Bc:  # sensitivities of watchdog curves are never nan here (every scorable patient has events)
            pass
        allp = np.arange(n)
        pairs = [(key("v2", f3), key("pre", f3)) for _, f3 in FORMS] + [(key("a4", f3), key("pre", f3)) for _, f3 in FORMS] + [(key("v2", f3), key("a4", f3)) for _, f3 in FORMS] + [(key("v2", "concat38"), key("pre", "single")), (key("a4", "concat38"), key("pre", "single"))]
        F = froc_cells(S, C, pairs, allp); T = tau5_cells(S, C, Bc, pairs)
        md += [f"## M3 and M3 + B4, {lab}: n = {n} ({', '.join(ids)})", "", "### Valid-FROC sensitivity (M3, oracle tau, mean FA/h budget)", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
        for k in C:
            md.append(f"| {k} | " + " | ".join(fmt(S.stat(C[k], allp, b)) for b in (0.25, 0.35, 0.50)) + " |")
        md += ["", "Paired difference (first minus second), 95% CI:", "", "| comparison | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
        for pr in pairs:
            md.append(f"| {pr[0]} - {pr[1]} | " + " | ".join(fmt(*F[pr][b][2:]) for b in (0.25, 0.35, 0.50)) + " |")
        md += ["", "### Tau 0.5 (non-oracle), paired over patients", "", "| arm | M3 sens | M3 FA/h | M3+B4 sens | M3+B4 FA/h | M3+B4 worst-patient FA/h |", "|---|---|---|---|---|---|"]
        j5 = S.j5
        for k in C:
            md.append(f"| {k} | {C[k]['sens'][:, j5].mean():.3f} | {C[k]['fa'][:, j5].mean():.3f} | {Bc[k]['sens'][:, j5].mean():.3f} | {Bc[k]['fa'][:, j5].mean():.3f} | {Bc[k]['fa'][:, j5].max():.2f} |")
        md += ["", "Differences at tau 0.5 (first minus second), 95% CI:", "", "| comparison | M3 sens | M3 FA/h | M3+B4 sens | M3+B4 FA/h | worst FA/h (first / second) |", "|---|---|---|---|---|---|"]
        for pr in pairs:
            r = T[pr]; md.append(f"| {pr[0]} - {pr[1]} | " + " | ".join(fmt(*r[(l, k)][2:]) for l, k in (("M3", "sens"), ("M3", "fa"), ("M3+B4", "sens"), ("M3+B4", "fa"))) + f" | {r[('M3+B4', 'worst')][0]:.2f} / {r[('M3+B4', 'worst')][1]:.2f} |")
        md.append("")
        for form, f3 in FORMS:
            pr = (key("v2", f3), key("pre", f3))
            for b in (0.25, 0.50):
                v = F[pr][b]
                if v[2] > 0 and v[3] > 0:
                    verdict_cells[coh][form].append(f"M3 valid-FROC <= {b:g}")
            if b4_pass(T[pr]):
                verdict_cells[coh][form].append("M3+B4 sens at equal-or-lower mean and worst FA/h")
        R[coh] = {"n": n, "ids": ids, "froc": {f"{a_} - {b_}": {str(b): v for b, v in d.items()} for (a_, b_), d in F.items()}, "tau5": {f"{a_} - {b_}": {f"{l}.{k}": v for (l, k), v in d.items()} for (a_, b_), d in T.items()}, "abs": {k: {str(b): S.stat(C[k], allp, b) for b in (0.25, 0.35, 0.5)} for k in C}}
    # ---------------------------------------------------------------- LOSO M0 on Siena (all 14) and Helsinki (all 79) + CHB-trained head
    for coh, lab in (("siena", "Siena (all 14 patients)"), ("helsinki", "Helsinki (all 79 neonates)")):
        M0 = {(arm, form): pickle.load(open(E / "m0" / f"{coh}_{arm}_{form}.pkl", "rb")) for arm in ARMS for form, _ in FORMS}
        ids = [r["id"] for r in M0[("pre", "single")]["loso"]]; n = len(ids)
        evs = {r["id"]: len(s17.events_runs(r["ts"], r["y"])) for r in M0[("pre", "single")]["loso"]}
        seiz = np.array([i for i, x in enumerate(ids) if evs[x] > 0]); allp = np.arange(n)
        md += [f"## LOSO M0 and CHB-trained head, {lab}: n = {n} ({len(seiz)} with seizure events; {n - len(seiz)} seizure-free)", ""]
        for mode, mlab in (("loso", "LOSO M0 (head from the other subjects)"), ("chb", "CHB-MIT-trained M0 head (cross-population zero-shot)")):
            C = {}; AU = {}
            for (arm, form), RR in M0.items():
                k = key(arm, "single" if form == "single" else "concat38"); C[k] = S.curves([s17.as_d(r) for r in RR[mode]])
                AU[k] = {"event": np.array([s17.event_auroc(r["ts"], r["y"], r["p"]) if (r["y"] == 1).any() else np.nan for r in RR[mode]]), "window": np.array([s17.window_auroc(r["y"], r["p"]) for r in RR[mode]])}
            pairs = [(key("v2", f3), key("pre", f3)) for _, f3 in FORMS] + [(key("a4", f3), key("pre", f3)) for _, f3 in FORMS] + [(key("v2", f3), key("a4", f3)) for _, f3 in FORMS] + [(key("v2", "concat38"), key("pre", "single")), (key("a4", "concat38"), key("pre", "single"))]
            pools = [("seizure subjects only", seiz)] + ([("all, seizure-free in the FA/h denominator", allp)] if coh == "helsinki" else [])
            for pname, pool in pools:
                F = froc_cells(S, C, pairs, pool, budgets=(0.25, 0.35, 0.50))
                md += [f"### {mlab}; valid FROC, pool: {pname} (n = {len(pool)})", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
                for k in C:
                    md.append(f"| {k} | " + " | ".join(fmt(S.stat(C[k], pool, b)) for b in (0.25, 0.35, 0.50)) + " |")
                md += ["", "| comparison | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
                for pr in pairs:
                    md.append(f"| {pr[0]} - {pr[1]} | " + " | ".join(fmt(*F[pr][b][2:]) for b in (0.25, 0.35, 0.50)) + " |")
                md.append("")
                R.setdefault(coh, {}).setdefault("m0", {})[f"{mode}|{pname}"] = {f"{a_} - {b_}": {str(b): v for b, v in d.items()} for (a_, b_), d in F.items()}
                if mode == "loso" and (coh == "siena" or pname.startswith("all")):
                    for form, f3 in FORMS:
                        pr = (key("v2", f3), key("pre", f3))
                        for b in (0.25, 0.50):
                            v = F[pr][b]
                            if v[2] > 0 and v[3] > 0:
                                verdict_cells[coh][form].append(f"LOSO M0 valid-FROC <= {b:g} ({pname})")
            md += [f"AUROC ({mlab}), mean over subjects with seizures, paired bootstrap:", "", "| comparison | event AUROC | window AUROC |", "|---|---|---|"]
            rng = np.random.default_rng(0); boots = [rng.integers(0, n, n) for _ in range(NB)]
            for k in C:
                pass
            md.append("| (levels) " + " ".join(f"{k}: {np.nanmean(AU[k]['event']):.3f}/{np.nanmean(AU[k]['window']):.3f};" for k in C) + " | |")
            for pr in pairs:
                cells = []
                for kk in ("event", "window"):
                    dd = AU[pr[0]][kk] - AU[pr[1]][kk]; lo, hi = ci_of([np.nanmean(dd[bt]) for bt in boots]); cells.append(fmt(float(np.nanmean(dd)), lo, hi))
                md.append(f"| {pr[0]} - {pr[1]} | " + " | ".join(cells) + " |")
            md.append("")
            R.setdefault(coh, {}).setdefault("auroc", {})[mode] = {k: {kk: float(np.nanmean(v)) for kk, v in AU[k].items()} for k in AU}
            if mode == "loso" and coh == "helsinki":
                fi = [i for i, x in enumerate(ids) if evs[x] == 0]
                md += [f"Seizure-free neonates ({len(fi)}): LOSO M0 false alarms/h at tau 0.5 (mean / median / worst): " + "; ".join(f"{k} {C[k]['fa'][fi, S.j5].mean():.2f} / {np.median(C[k]['fa'][fi, S.j5]):.2f} / {C[k]['fa'][fi, S.j5].max():.2f}" for k in C), ""]
    # ---------------------------------------------------------------- bar
    md += ["## Cells that meet 'beats pretrained' (v2 - pretrained, same feature form; higher AND paired 95% CI excludes 0)", ""]
    for form, _ in FORMS:
        md.append(f"- form {form}: " + "; ".join(f"{c}: {verdict_cells[c][form] or 'none'}" for c in verdict_cells))
    R["verdict_cells"] = verdict_cells
    (E / "eval_tables.md").write_text("\n".join(md) + "\n"); (E / "eval_results.json").write_text(json.dumps(R, indent=1, default=str)); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("m0"); m.add_argument("--cohorts", nargs="+", default=["siena", "helsinki"]); m.add_argument("--arms", nargs="+", default=list(ARMS))
    sub.add_parser("eval")
    a = ap.parse_args()
    stage_m0(a) if a.cmd == "m0" else stage_eval(a)
