#!/usr/bin/env python3
"""METHOD 3, 0-shot unlabeled "digital twin" cohort routing (M0_twin). PRE-REGISTERED before any M0_twin score existed (this header was written first and is not edited afterwards).

Strictly 0-shot: for a target subject i NO label of i is ever read; only the first T minutes (T = 5, 15, 30) of i's own UNLABELED windows are used, to weight the reference subjects. References are strictly leave-one-subject-out
(every fit, standardization, summary and weight uses the other subjects of the cohort only; the target never enters). Encoder: CBraMod (primary; LaBraM / universal-brain are not run for Method 3).
Space: per-dimension z-score from the reference (mu_i, sd_i of the other subjects, as in the 06a pipeline), then L2 normalisation (the space the solver sees).
Summaries: every subject j (and the target) is summarised by (mu_j, sigma_j) = per-dimension mean and standard deviation of its FIRST T MINUTES of windows in that space (same protocol for the target and the references; Sleep-EDF: first
T minutes of Night 1). d(i, j) = ||mu_i - mu_j||^2 + ||sigma_i - sigma_j||^2; scale_i = median_j d(i, j); w_ij = softmax_j(-d(i, j) / (tau * scale_i)).
tau_sim is chosen per target and per T by an INNER leave-one-subject-out CV on the reference cohort only: up to 10 evenly spaced inner subjects j (never i), each scored with weights built from its own first-T minutes over R_i \\ {j}, the
head refit on R_i \\ {j} at reference stride 8, metric = window AUROC on the inner subject's windows after its first T minutes (Sleep-EDF: Night-2 macro-F1); grid tau in {0.1, 0.3, 1, 3, inf} (units of scale_i), ties to the larger tau.
Variants:
  M0_twin_refit  one global head (06a / fit_global_head objective: class-balanced multinomial LR, beta 0.5, lambda_l2 1e-3) refit on the reference windows (stride 1) with row weight R * w_ij (tau = inf reproduces raw M0 exactly; checked).
  M0_twin_ens    sum_j w_ij * seizure-logit-margin of M3_j^(-i), over the reference subjects j that have a patch (>= 4 events under the 06a split rule); M3_j^(-i) = the 06a pipeline for j (reference = all subjects except i AND j;
                 anchored patch on j's fit slice, gate on j's certify slice, M0 when the gate refuses) applied to the target windows; weights are the softmax over those subjects only, with the tau chosen for the refit variant at the same T.
                 Not run on Sleep-EDF (2,775 nested reference fits; the gate refuses 93-97% there, so M3_j is mostly M0_j).
Evaluation (target windows AFTER the first T minutes, raw M0 and both variants on the same windows; no label of the target is used to build anything): valid-FROC at mean FA/h <= 0.25 / 0.35 / 0.50 (60 s re-paged alarms, predicted-positive
fraction <= 5%, 89 thresholds), event AUROC and window AUROC, FA/h at tau 0.5 (mean and worst patient); Sleep-EDF Night-2 macro-F1. Paired subject bootstrap, 10,000 resamples, seed 20261214, conditional-drop counts reported.
Cohorts: (i) CHB-MIT CBraMod, all 23 shards (17 with >= 4 events + the 6 excluded patients, reported separately too); (ii) Sleep-EDF 75 subjects, T = 5 and 30; (iii) Helsinki 79 neonates (pool = all 79, seizure-free neonates in the FA
denominator, as in 18a); (iv) Siena 14 adults. T = 15 min is the primary T for (i), (iii), (iv).

PASS BAR (Method 3). M0_twin (either variant; T = 15 for (i), (iii), (iv); T = 5 or 30 for (ii)) beats raw M0 with the paired 95% CI strictly above 0 on AT LEAST TWO of:
  (i) CHB-MIT 23: event-AUROC difference, or valid-FROC at <= 0.50 FA/h, with CI > 0 (for the FROC route the worst-patient FA/h at tau 0.5 must not exceed raw M0's);
  (ii) Sleep-EDF Night-2 macro-F1 difference >= +0.015 with CI > 0 at T = 5 or 30;
  (iii) Helsinki 79: valid-FROC at <= 0.25 or <= 0.50 (all-79 pool), or event AUROC, with CI > 0;
  (iv) Siena 14: valid-FROC at <= 0.25 or <= 0.50, or event AUROC, with CI > 0.
If the bar is not met the method FAILS; no rescue, no new arms after the numbers.
usage: python scripts/22c_digital_twin_m0.py [--cohorts chb siena hel sleep]"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _eval_common as E  # noqa: E402
from steadystate import certify_patch, fit_anchored_patch  # noqa: E402
from steadystate.solver import GlobalHead, _class_sample_weights, _l2_normalize, _solve_multinomial_lbfgs  # noqa: E402

DATA = Path.home() / "steadystate-data"
OUT = Path(__file__).resolve().parents[1] / "results/sprint"
TS_MIN = (5, 15, 30)
TAU_GRID = (0.1, 0.3, 1.0, 3.0, np.inf)
INNER_SUBJECTS, INNER_STRIDE = 10, 8
SLEEP_KEYS = ["Wake", "N1", "N2", "N3", "REM"]
COH = {"chb": ("CHB-MIT CBraMod", DATA / "embeddings/cbramod/chb-mit", "cb"), "siena": ("Siena CBraMod", DATA / "siena/emb/pre", "siena"), "hel": ("Helsinki CBraMod", DATA / "helsinki/emb/pre", "hel_cb"),
       "sleep": ("Sleep-EDF CBraMod", DATA / "embeddings/cbramod/sleep-edf", "sleep_cb_last")}


def first_t(p: dict, minutes: float) -> np.ndarray:
    """indices of the first `minutes` of the (time-sorted) recording; Sleep-EDF: of Night 1"""
    ix = np.where(p["session"] == 0)[0] if p.get("sleep") else np.arange(len(p["ts"]))
    return ix[p["ts"][ix] < p["ts"][ix[0]] + 60.0 * minutes]


def summ(X: np.ndarray, ix: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = _l2_normalize((X[ix] - mu) / sd)
    return z.mean(0), z.std(0)


def softmax_w(d: np.ndarray, tau: float) -> np.ndarray:
    if not np.isfinite(tau):
        return np.full(len(d), 1.0 / len(d))
    scale = max(float(np.median(d)), 1e-12); a = -d / (tau * scale); a -= a.max(); w = np.exp(a); return w / w.sum()


def weighted_head(Zref: np.ndarray, y: np.ndarray, row_w: np.ndarray, n_classes: int) -> GlobalHead:
    """fit_global_head's objective (beta 0.5, lambda_l2 1e-3, no temperature) with extra row weights; row_w == 1 reproduces fit_global_head"""
    sw = _class_sample_weights(y, n_classes, beta=0.5) * row_w
    W, b = _solve_multinomial_lbfgs(_l2_normalize(Zref), y, n_classes, sample_w=sw, lambda_l2=1e-3)
    return GlobalHead(weight=W, bias=b, temperature=1.0, n_classes=n_classes)


def inner_metric(head: GlobalHead, Zj: np.ndarray, p: dict, skip: np.ndarray, sleep: bool) -> float:
    pr = head.predict_proba(Zj)
    if sleep:
        te = np.where(p["session"] == 1)[0]; return E.macro_f1(p["y"][te], pr[te].argmax(1), 5)
    keep = np.ones(len(p["y"]), bool); keep[skip] = False
    return E.window_auroc(p["y"][keep], pr[keep, 1])


def choose_tau(P, i, ctx_mu, ctx_sd, T, sleep, n_classes, Zsub, ysub, subj_sub) -> tuple[float, dict]:
    R = [j for j in range(len(P)) if j != i]
    inner = [R[k] for k in np.unique(np.linspace(0, len(R) - 1, min(INNER_SUBJECTS, len(R))).round().astype(int))]
    S = {j: summ(P[j]["X"], first_t(P[j], T), ctx_mu, ctx_sd) for j in R}
    scores = {tau: [] for tau in TAU_GRID}
    for j in inner:
        others = [k for k in R if k != j]
        d = np.array([np.sum((S[j][0] - S[k][0]) ** 2) + np.sum((S[j][1] - S[k][1]) ** 2) for k in others])
        Zj = (P[j]["X"] - ctx_mu) / ctx_sd; skip = first_t(P[j], T)
        for tau in TAU_GRID:
            w = softmax_w(d, tau); wj = dict(zip(others, w)); rw = np.array([wj.get(s, 0.0) for s in range(len(P))])[subj_sub] * len(others)
            m = rw > 0
            h = weighted_head(Zsub[m], ysub[m], rw[m], n_classes)
            v = inner_metric(h, Zj, P[j], skip, sleep)
            if np.isfinite(v):
                scores[tau].append(v)
    mean = {tau: (float(np.mean(v)) if v else float("nan")) for tau, v in scores.items()}
    best = max(TAU_GRID, key=lambda t: ((mean[t] if np.isfinite(mean[t]) else -1.0), TAU_GRID.index(t)))  # ties -> larger tau
    return float(best), {str(k): v for k, v in mean.items()}


def nested_ctx(P, i, j, cache: Path, n_classes=2):
    """LOSO context excluding both i and j (symmetric: cached per unordered pair)"""
    a, b = sorted((P[i]["id"], P[j]["id"])); f = cache / f"{a}__{b}.npz"
    if f.exists():
        z = np.load(f); return z["mu"], z["sd"], GlobalHead(weight=z["W"], bias=z["b"], temperature=float(z["T"]), n_classes=2), z["cov"]
    others = [k for k in range(len(P)) if k not in (i, j)]
    ref = np.concatenate([P[k]["X"] for k in others]); y_ref = np.concatenate([P[k]["y"] for k in others])
    mu, sd = ref.mean(0), ref.std(0) + 1e-6; ref -= mu; ref /= sd
    from steadystate import compute_anchor_stats, fit_global_head
    g = fit_global_head(ref, y_ref, n_classes); cov = compute_anchor_stats(ref).covariance; del ref
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, mu=mu, sd=sd, W=g.weight, b=g.bias, T=np.asarray(g.temperature), cov=cov)
    return mu, sd, g, cov


def patch_margin(P, i, j, cache: Path) -> np.ndarray:
    """seizure-logit margin of M3_j^(-i) on ALL windows of the target i (j has >= 4 events); M0_j (base head without i and j) when j's gate refuses"""
    from steadystate.solver import AnchorStats
    mu, sd, g, cov = nested_ctx(P, i, j, cache)
    pj = P[j]; sp = E.patient_split(pj); Zj = (pj["X"] - mu) / sd; y = pj["y"]
    s = {k: g.logits(Zj[ix]) for k, ix in (("fit", sp.fit), ("sel", sp.select), ("cer", sp.certify))}
    p0c = g.predict_proba(Zj[sp.certify])
    m2 = fit_anchored_patch(s["fit"], Zj[sp.fit], y[sp.fit], 2, anchor=AnchorStats(covariance=cov, n_rows=0), s_base_val=s["sel"], h_val=Zj[sp.select], y_val=y[sp.select], critical_classes=(1,))
    cert = certify_patch(p0c, m2.predict_proba(s["cer"], Zj[sp.certify]), y[sp.certify], 2, E.OPTION_KEYS, E.POLICY)
    Zi = (P[i]["X"] - mu) / sd; base = g.logits(Zi)
    lg = m2.predict_logits(base, Zi) if cert.passed else base
    return (lg[:, 1] - lg[:, 0]).astype(np.float64)


def run_target(P, i, key, cache_ctx, cache_nest, with_ens, sleep, n_classes, elig, log):
    p = P[i]; ctx = E.build_loso_ctx(P, i, cache=cache_ctx, n_classes=n_classes); mu, sd = ctx.mu, ctx.sd
    R = [j for j in range(len(P)) if j != i]
    Zfull = {}  # standardised target windows
    Zi = (p["X"] - mu) / sd
    # reference rows at stride 8 for the inner CV, stride 1 for the final refit
    def stack(stride):
        idx = [np.arange(0, len(P[j]["y"]), stride) for j in R]
        Z = np.concatenate([(P[j]["X"][ix] - mu) / sd for j, ix in zip(R, idx)]); y = np.concatenate([P[j]["y"][ix] for j, ix in zip(R, idx)]); sj = np.concatenate([np.full(len(ix), j) for j, ix in zip(R, idx)])
        return Z, y, sj
    Zs, ys, sjs = stack(INNER_STRIDE)
    Zf = yf = sjf = None
    out = {"id": p["id"], "T": {}}
    pr_m0 = ctx.glob.predict_proba(Zi)
    out["m0"] = pr_m0
    ens_cache = {}
    for T in TS_MIN:
        if sleep and T == 15:
            continue
        tau, cvm = choose_tau(P, i, mu, sd, T, sleep, n_classes, Zs, ys, sjs)
        S_i = summ(p["X"], first_t(p, T), mu, sd); S = {j: summ(P[j]["X"], first_t(P[j], T), mu, sd) for j in R}
        d = np.array([np.sum((S_i[0] - S[j][0]) ** 2) + np.sum((S_i[1] - S[j][1]) ** 2) for j in R])
        w = softmax_w(d, tau)
        if Zf is None:
            Zf, yf, sjf = stack(1)
        rw = np.zeros(len(P)); rw[R] = w * len(R); h = weighted_head(Zf, yf, rw[sjf], n_classes)
        rec = {"tau": tau, "cv": cvm, "w_max": float(w.max()), "n_eff": float(1.0 / np.sum(w ** 2)), "refit": h.predict_proba(Zi), "nearest": P[R[int(np.argmin(d))]]["id"]}
        if not np.isfinite(tau):  # tau = inf must reproduce raw M0 (checked on the first target)
            rec["inf_check"] = float(np.abs(rec["refit"] - pr_m0).max())
        if with_ens:
            E_i = [j for j in elig if j != i]
            for j in E_i:
                if j not in ens_cache:
                    ens_cache[j] = patch_margin(P, i, j, cache_nest)
            dj = np.array([np.sum((S_i[0] - S[j][0]) ** 2) + np.sum((S_i[1] - S[j][1]) ** 2) for j in E_i]); wj = softmax_w(dj, tau)
            marg = sum(wk * ens_cache[j] for wk, j in zip(wj, E_i)); pe = 1.0 / (1.0 + np.exp(-marg)); rec["ens"] = np.stack([1 - pe, pe], 1)
            rec["ens_n"] = len(E_i)
        out["T"][T] = rec
        log(f"  [{key}] {p['id']} T={T}: tau {tau:g}  n_eff {rec['n_eff']:.1f}/{len(R)}  nearest {rec['nearest']}" + (f"  tau=inf check {rec['inf_check']:.1e}" if "inf_check" in rec else ""))
    return out


def evaluate_binary(P, results, key, label, T, eval_ids) -> tuple[list[str], dict]:
    ids = [r["id"] for r in results if r["id"] in eval_ids]; byid = {r["id"]: r for r in results}; pid = {p["id"]: p for p in P}
    S, sc = [], {"M0 (raw)": [], "M0_twin_refit": [], "M0_twin_ens": []}; au = {k: [] for k in sc}; ev_au = {k: [] for k in sc}
    for i in ids:
        p = pid[i]; keep = np.ones(len(p["y"]), bool); keep[first_t(p, T)] = False; r = byid[i]; rec = r["T"][T]
        S.append(E.stream(p["ts"][keep], p["y"][keep], p["window_sec"], i))
        for k, pr in (("M0 (raw)", r["m0"]), ("M0_twin_refit", rec["refit"]), ("M0_twin_ens", rec.get("ens"))):
            if pr is None:
                continue
            v = pr[keep, 1]; sc[k].append(v); au[k].append(E.window_auroc(p["y"][keep], v)); ev_au[k].append(E.event_auroc(p["ts"][keep], p["y"][keep], v))
    arms = {k: v for k, v in sc.items() if v}
    C = {k: E.froc_curves(S, v) for k, v in arms.items()}; W = E.boot_weights(len(ids))
    md = [f"#### {label}, T = {T} min, n = {len(ids)} ({', '.join(ids) if len(ids) <= 30 else str(len(ids)) + ' subjects'})", "", "| arm | valid-FROC <= 0.25 | <= 0.35 | <= 0.50 | event AUROC | window AUROC | tau 0.5: sens / FA mean / FA worst |", "|---|---|---|---|---|---|---|"]
    res = {"n": len(ids)}
    for k, c in C.items():
        cells = []
        for b in E.BUDGETS:
            if k == "M0 (raw)":
                cells.append(f"{E.froc_stat(c, None, b):.3f}")
            else:
                r_ = E.paired_froc_ci(c, C["M0 (raw)"], b, W); cells.append(f"{r_['a']:.3f} ({r_['diff']:+.3f} [{r_['lo']:+.3f}, {r_['hi']:+.3f}]; drop {r_['n_drop']})"); res[f"{k}|froc{b}"] = r_
        a_e, b_e = np.array(ev_au[k]), np.array(ev_au["M0 (raw)"]); a_w, b_w = np.array(au[k]), np.array(au["M0 (raw)"])
        if k == "M0 (raw)":
            ea, wa = f"{np.nanmean(a_e):.3f}", f"{np.nanmean(a_w):.3f}"
        else:
            de, dw = E.paired_subject_bootstrap(a_e, b_e), E.paired_subject_bootstrap(a_w, b_w); res[f"{k}|event_auroc"] = de; res[f"{k}|window_auroc"] = dw
            ea, wa = f"{np.nanmean(a_e):.3f} ({E.fmt_ci(de[:3])})", f"{np.nanmean(a_w):.3f} ({E.fmt_ci(dw[:3])})"
        res[f"{k}|worst_fa05"] = float(c["fa"][:, E.J5].max()); res[f"{k}|fa05"] = float(c["fa"][:, E.J5].mean())
        md.append(f"| {k} | " + " | ".join(cells) + f" | {ea} | {wa} | {np.nanmean(c['sens'][:, E.J5]):.3f} / {c['fa'][:, E.J5].mean():.2f} / {c['fa'][:, E.J5].max():.2f} ({ids[int(np.argmax(c['fa'][:, E.J5]))]}) |")
    md.append("")
    return md, res


def evaluate_sleep(P, results, T) -> tuple[list[str], dict]:
    pid = {p["id"]: p for p in P}; ids = [r["id"] for r in results]; m0, tw = [], []
    for r in results:
        p = pid[r["id"]]; te = np.where(p["session"] == 1)[0]
        m0.append(E.macro_f1(p["y"][te], r["m0"][te].argmax(1), 5)); tw.append(E.macro_f1(p["y"][te], r["T"][T]["refit"][te].argmax(1), 5))
    d = E.paired_subject_bootstrap(np.array(tw), np.array(m0)); taus = [r["T"][T]["tau"] for r in results]
    md = [f"#### Sleep-EDF, T = {T} min of Night 1 (unlabeled), Night-2 macro-F1, n = {len(ids)}", "", f"raw M0 {np.mean(m0):.4f}; M0_twin_refit {np.mean(tw):.4f}; difference {E.fmt_ci(d[:3], 4)}. tau_sim chosen by inner CV: " + ", ".join(f"{t:g}: {sum(1 for x in taus if x == t)}" for t in TAU_GRID) + " subjects.", ""]
    return md, {"diff": d[:3], "m0": float(np.mean(m0)), "twin": float(np.mean(tw)), "n": len(ids)}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cohorts", nargs="+", default=["chb", "siena", "hel", "sleep"]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "22c").mkdir(exist_ok=True); (OUT / "logs").mkdir(exist_ok=True)
    md = ["# Method 3: 0-shot digital-twin M0 (scripts/22c_digital_twin_m0.py)", ""]; summary: dict = {}
    logf = open(OUT / "logs/22c_detail.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    for key in a.cohorts:
        label, path, ctag = COH[key]; t0 = time.time(); sleep = key == "sleep"; nc = 5 if sleep else 2
        shards = E.load_cohort_shards(path)
        P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "session": s["session"], "window_sec": s["window_sec"], "X": s["h_last"], "sleep": sleep} for s in shards]
        elig = [j for j, p in enumerate(P) if (not sleep) and E.patient_split(p) is not None]
        md += [f"## {label}: {len(P)} shards from `{E.find_shard_dir(path)}` (window {shards[0]['window_sec']:g} s); subjects with a patch (>= 4 events): {len(elig)}", ""]
        results = []
        for i in range(len(P)):
            r = run_target(P, i, key, OUT / "cache" / ctag, OUT / "cache" / f"nest_{key}", with_ens=not sleep and len(elig) > 0, sleep=sleep, n_classes=nc, elig=elig, log=log); results.append(r)
        pickle.dump(results, open(OUT / "22c" / f"{key}.pkl", "wb"))
        if not sleep:
            chk = [r["T"][15].get("inf_check") for r in results if "inf_check" in r["T"][15]]
            md += [f"tau = inf reproduces raw M0: max |p - p_M0| over the targets where tau = inf was chosen = {max(chk):.2e} (n = {len(chk)})." if chk else "tau = inf was never chosen.", ""]
            for T in TS_MIN:
                m, s = evaluate_binary(P, results, key, label, T, [p["id"] for p in P]); md += m; summary[f"{key}|T{T}|all"] = s
                if key == "chb":
                    ex = [p["id"] for j, p in enumerate(P) if j not in elig]
                    m, s = evaluate_binary(P, results, key, label + " (the 6 patients with < 4 seizures; M3 cannot serve them)", T, ex); md += m; summary[f"{key}|T{T}|excluded"] = s
                    m, s = evaluate_binary(P, results, key, label + " (the 17 patients with >= 4 seizures)", T, [p["id"] for j, p in enumerate(P) if j in elig]); md += m; summary[f"{key}|T{T}|eligible"] = s
        else:
            for T in (5, 30):
                m, s = evaluate_sleep(P, results, T); md += m; summary[f"sleep|T{T}"] = s
        (OUT / "22c_report.md").write_text("\n".join(md) + "\n"); (OUT / "22c_summary.json").write_text(json.dumps(summary, indent=1, default=float))
        log(f"[{key}] done in {time.time() - t0:.0f}s")
    # verdict
    def ci_pos(t):
        return bool(np.isfinite(t[0]) and t[0] > 0 and t[1] > 0)
    cells = {}
    for var in ("M0_twin_refit", "M0_twin_ens"):
        c = {}
        s = summary.get("chb|T15|all")
        if s:
            fr = s.get(f"{var}|froc0.5")
            c["i"] = bool(ci_pos(s.get(f"{var}|event_auroc", (np.nan,) * 3)) or (fr and fr["diff"] > 0 and fr["lo"] > 0 and s[f"{var}|worst_fa05"] <= s["M0 (raw)|worst_fa05"]))
        s5, s30 = summary.get("sleep|T5"), summary.get("sleep|T30")
        if s5 and var == "M0_twin_refit":
            c["ii"] = any(x["diff"][0] >= 0.015 and x["diff"][1] > 0 for x in (s5, s30))
        for nm, kk in (("iii", "hel"), ("iv", "siena")):
            s = summary.get(f"{kk}|T15|all")
            if s:
                c[nm] = bool(ci_pos(s.get(f"{var}|event_auroc", (np.nan,) * 3)) or any((s.get(f"{var}|froc{b}") or {"diff": -1, "lo": -1})["lo"] > 0 and s[f"{var}|froc{b}"]["diff"] > 0 for b in (0.25, 0.5)))
        cells[var] = c
    ncell = {k: sum(bool(c.get(x)) for c in cells.values()) for k in ("i", "ii", "iii", "iv") for x in (k,)}
    ok = sum(1 for k in ("i", "ii", "iii", "iv") if any(c.get(k) for c in cells.values()))
    md += ["## Verdict against the pre-registered bar", "", *[f"- {var}: " + ", ".join(f"({k}) {'PASS' if v else 'no'}" for k, v in c.items()) for var, c in cells.items()],
           f"- cells passed by either variant: {[k for k in ('i', 'ii', 'iii', 'iv') if any(c.get(k) for c in cells.values())]} ({ok} of 4; need 2). Method 3: **{'PASS' if ok >= 2 else 'FAIL'}**", ""]
    summary["verdict"] = {"cells": cells, "n_cells": ok, "pass": ok >= 2}
    (OUT / "22c_report.md").write_text("\n".join(md) + "\n"); (OUT / "22c_summary.json").write_text(json.dumps(summary, indent=1, default=float)); print("\n".join(md[-6:]))


if __name__ == "__main__":
    main()
