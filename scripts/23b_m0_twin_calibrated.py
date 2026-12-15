#!/usr/bin/env python3
"""PROBE 2 (23b): 0-shot background-calibrated M0_twin and few-shot M0_twin -> M3. PRE-REGISTERED (plan Test 1B, supersedes my first brief); written before any 23b score existed.

HONESTY. The lead came from the method sprint's 21c: M0_twin_refit raised CHB-MIT event AUROC but lost valid FROC because weighting the reference subjects shifted the logit intercept. So CHB-MIT (and Helsinki, Siena, Sleep-EDF, which 21c also scored) are DESIGN
data. SeizeIT2 has never been run through any twin variant: it is the FRESH cohort and the verdict is stated on it separately; the plan's bar as written (CHB-MIT or SeizeIT2) is ALSO evaluated and both readings are reported.

RE-DERIVED HEADLINE. The "+7.8 pts" is the CHB-MIT 23-patient event-AUROC gain of M0_twin_refit over raw M0 at T = 5 min (+0.078 [+0.015, +0.158], 21c_report). At the primary T = 15 min that cell is +0.055 [+0.013, +0.110] (ens +0.039). This script recomputes both from the sprint pickle
and from my own refit (T = 15) and prints them next to the stored values.

Method (all label-free for the target; unlabeled = the first T = 15 min of the target's own windows):
  space: per-dimension z-score with the LOSO reference (mu_i, sd_i of the other subjects), then L2 normalisation (the solver's space), exactly 21c.
  M0_twin_refit (21c, unchanged definition; this script re-implements it and must reproduce the sprint's stored tau and probabilities on CHB-MIT to 1e-4): summary (mu_j, sigma_j) of each subject's first 15 min; d(i,j) = ||mu_i-mu_j||^2 + ||sigma_i-sigma_j||^2 (diagonal Wasserstein-2
    squared); w_ij = softmax_j(-d/(tau*median_j d)); tau in {0.1, 0.3, 1, 3, inf} by inner LOSO CV on the reference subjects (up to 10 inner subjects, reference stride 8, window AUROC after the inner subject's first 15 min, ties to the larger tau); head = class-balanced
    (beta 0.5, l2 1e-3) multinomial LR refit on the reference rows with weight R*w_ij.
  M0_twin_cal (new): H_i = the refit head of target i. margin(x) = logit_seizure - logit_nonseizure of H_i. For every reference subject j: q99_j = 99th percentile of margin over j's first-15-min windows (labels ignored for j, the same estimator as for the target); the cohort median qbar = median_j q99_j.
    For the target: q99_i = 99th percentile of margin over its own first 15 min (labels never read). Shift delta_i = qbar - q99_i; calibrated seizure probability = sigmoid(margin(x) + delta_i). Nothing else changes (no label of the target, no future window).
  Exploratory control (not in the bar): the same recipe applied to raw M0 ("M0_cal").
  M0_twin -> M3 (new, few-shot): the unchanged solver (E.fit_m3 = fit_naive_probe / fit_anchored_patch / certify_patch with the unchanged policy, strict `events` split, fail-closed) with the base head replaced by H_i (z-scored with the same mu_i, sd_i, same anchor covariance); the
    B4 watchdog fallback is that arm's own M0 (H_i at tau 0.5). Compared with the standard M0 -> M3 (and M3 + B4) on the same test slices.
Cohorts and n: CHB-MIT CBraMod (23 patients 0-shot; subsets of 17 with >= 4 events and the 6 others; few-shot on the 17), SeizeIT2 h_jepa+h_classic and h_eeg (23 scorable patients of the 25 locked; reference = the other 24 locked patients at the 20c stride: every seizure window + every 8th window,
so SeizeIT2 inner CV / refit run on that same subsample; first-15-min summaries and q99 use ALL windows of the first 15 min).
0-shot evaluation windows: all windows of the target after its first 15 min (21c protocol), vs raw M0 on the same windows. Few-shot: the `events` test slice. Statistics: locked (valid FROC <= 5% predicted-positive, 89 thresholds, 60 s re-paged, mean-FA/h budgets 0.25 / 0.35 / 0.50,
paired subject bootstrap 10,000, seed 20261214, 95% percentile CI, conditional drops reported); event and window AUROC; tau = 0.5 sensitivity / mean FA/h / worst FA/h.

PASS BAR (the plan's):
  (i)  0-shot: M0_twin_cal beats raw M0 on valid-FROC at <= 0.25 or at <= 0.50 FA/h (difference > 0, paired 95% CI lower bound > 0) on CHB-MIT (n = 23) or on SeizeIT2 (n = 23; either representation), OR
  (ii) few-shot: M0_twin -> M3 beats standard M0 -> M3 (difference > 0, CI lower bound > 0) on valid-FROC at <= 0.25 or <= 0.50 FA/h for M3, or for M3 + B4 (sensitivity at the same mean-FA/h budgets), on CHB-MIT (n = 17) or SeizeIT2 (n = 23; either representation).
Reported readings: (A) the plan's bar as written (any listed cohort); (B) fresh cohort SeizeIT2 only (the verdict that is not contaminated by the design). Multiplicity is stated (2 reps x 3 cells...), not corrected. A FAIL is a fine outcome; extras go under Exploratory.
usage: python scripts/23b_m0_twin_calibrated.py [--cohorts chb sz_jc sz_eeg]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _eval_common as E  # noqa: E402
from steadystate.solver import GlobalHead, _class_sample_weights, _l2_normalize, _solve_multinomial_lbfgs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/followups"
D = Path.home() / "steadystate-data"
SPRINT = Path("/Users/seth/sites/listeningpost/steadystate-method-sprint/results/sprint")
SZ = D / "seizeit2"
T_MIN = 15.0
TAU_GRID = (0.1, 0.3, 1.0, 3.0, np.inf)
INNER_SUBJECTS, INNER_STRIDE = 10, 8
EXPLORE_GAINS = False
SZ_REPS = {"sz_jc": "h_jepa+h_classic", "sz_eeg": "h_eeg"}


# ------------------------------------------------------------------------------------------------------------------ twin pieces (21c definitions)
def summ(Z):
    z = _l2_normalize(Z)
    return z.mean(0), z.std(0)


def softmax_w(d, tau):
    if not np.isfinite(tau):
        return np.full(len(d), 1.0 / len(d))
    scale = max(float(np.median(d)), 1e-12); a = -d / (tau * scale); a -= a.max(); w = np.exp(a); return w / w.sum()


def weighted_head(Zref, y, row_w):
    sw = _class_sample_weights(y, 2, beta=0.5) * row_w
    W, b = _solve_multinomial_lbfgs(_l2_normalize(Zref), y, 2, sample_w=sw, lambda_l2=1e-3)
    return GlobalHead(weight=W, bias=b, temperature=1.0, n_classes=2)


def margin(head, Z):
    lg = head.logits(Z); return (lg[:, 1] - lg[:, 0]).astype(np.float64)


def twin_for_target(P, i, ctx):
    """P[j]: id, X (reference rows), y, ts (of those rows), F (all first-15-min windows, raw features), Fy. returns dict with refit head, tau, weights, margins"""
    mu, sd = ctx.mu, ctx.sd; R = [j for j in range(len(P)) if j != i]
    Fz = {j: (P[j]["F"] - mu) / sd for j in range(len(P))}
    S = {j: summ(Fz[j]) for j in range(len(P))}
    # reference rows, standardised (inner CV at stride 8, final refit at stride 1)
    def stack(stride):
        idx = [np.arange(0, len(P[j]["y"]), stride) for j in R]
        Z = np.concatenate([(P[j]["X"][ix] - mu) / sd for j, ix in zip(R, idx)]); y = np.concatenate([P[j]["y"][ix] for j, ix in zip(R, idx)]); sj = np.concatenate([np.full(len(ix), j) for j, ix in zip(R, idx)])
        return Z, y, sj
    Zs, ys, sjs = stack(INNER_STRIDE)
    inner = [R[k] for k in np.unique(np.linspace(0, len(R) - 1, min(INNER_SUBJECTS, len(R))).round().astype(int))]
    scores = {tau: [] for tau in TAU_GRID}
    for j in inner:
        others = [k for k in R if k != j]
        d = np.array([np.sum((S[j][0] - S[k][0]) ** 2) + np.sum((S[j][1] - S[k][1]) ** 2) for k in others])
        Zj = (P[j]["X"] - mu) / sd; keep = P[j]["ts"] >= P[j]["ts"][0] + 60.0 * T_MIN if False else P[j]["ts"] >= P[j]["t0"] + 60.0 * T_MIN
        for tau in TAU_GRID:
            w = softmax_w(d, tau); wj = dict(zip(others, w)); rw = np.array([wj.get(s, 0.0) for s in range(len(P))])[sjs] * len(others); m = rw > 0
            h = weighted_head(Zs[m], ys[m], rw[m]); pr = h.predict_proba(Zj)
            v = E.window_auroc(P[j]["y"][keep], pr[keep, 1])
            if np.isfinite(v):
                scores[tau].append(v)
    mean = {tau: (float(np.mean(v)) if v else float("nan")) for tau, v in scores.items()}
    tau = max(TAU_GRID, key=lambda t: ((mean[t] if np.isfinite(mean[t]) else -1.0), TAU_GRID.index(t)))
    d = np.array([np.sum((S[i][0] - S[j][0]) ** 2) + np.sum((S[i][1] - S[j][1]) ** 2) for j in R]); w = softmax_w(d, tau)
    Zf, yf, sjf = stack(1); rw = np.zeros(len(P)); rw[R] = w * len(R)
    head = weighted_head(Zf, yf, rw[sjf]); del Zf
    return {"head": head, "tau": float(tau), "cv": {str(k): v for k, v in mean.items()}, "n_eff": float(1.0 / np.sum(w ** 2)), "R": R, "Fz": Fz}


def calibrate(head, ctx_head_unused, Fz, i, R):
    """delta_i = median_j q99_j(first 15 min, margin of `head`) - q99_i"""
    q = {j: float(np.percentile(margin(head, Fz[j]), 99)) for j in range(len(Fz))}
    qbar = float(np.median([q[j] for j in R])); return qbar - q[i], qbar, q[i]


# ------------------------------------------------------------------------------------------------------------------ cohorts
def chb_cohort():
    sh = E.load_cohort_shards(D / "embeddings/cbramod/chb-mit")
    P = []
    for s in sh:
        t0 = s["ts"][0]; F = s["h_last"][s["ts"] < t0 + 60.0 * T_MIN]
        P.append({"id": s["id"], "ts": s["ts"], "y": s["y"], "X": s["h_last"], "F": F, "t0": t0, "Fy": s["y"][: len(F)], "window_sec": s["window_sec"], "full": None})
    return P, "chb"


def sz_cohort(rep):
    import importlib.util
    ids = json.loads((SZ / "cohort.json").read_text())["eval"]; P = []
    for sid in ids:
        z = np.load(SZ / "merged" / f"eval_{sid}.npz"); o = np.argsort(z["ts"], kind="stable"); ts = z["ts"][o]; y = z["y"][o].astype(int)
        j = np.load(SZ / "jepa" / f"jepa_{sid}.npy") if rep.startswith("h_jepa") else None
        X = (z["classic"].astype(np.float32) if rep == "h_classic" else (z["e0"].astype(np.float32) + z["e1"].astype(np.float32)) / 2 if rep == "h_eeg" else np.concatenate([j.astype(np.float32), z["classic"].astype(np.float32)], 1))[o]
        keep = np.where((y == 1) | (np.arange(len(y)) % 8 == 0))[0]; nf = int((ts < ts[0] + 60.0 * T_MIN).sum())
        P.append({"id": sid, "ts": ts[keep], "y": y[keep], "X": X[keep].astype(np.float32), "F": X[:nf].astype(np.float32), "t0": ts[0], "Fy": y[:nf], "window_sec": 8.0, "full": (ts, y, X)})
    return P, f"sz_{rep}"


def run_cohort(kind):
    if kind == "chb":
        P, tag = chb_cohort(); cache = OUT / "cache" / "cb"; sprint = pickle.loads((SPRINT / "21c/chb.pkl").read_bytes()); sp_by = {r["id"]: r for r in sprint}
    else:
        P, tag = sz_cohort(SZ_REPS[kind]); cache = OUT / "cache" / tag; sp_by = {}
    res = {"tag": tag, "patients": {}, "skipped": {}}; t00 = time.time()
    for i, p in enumerate(P):
        t1 = time.time()
        # full-resolution target series
        if kind == "chb":
            ts, y, X = p["ts"], p["y"], p["X"]
        else:
            ts, y, X = p["full"]
        ctx = E.build_loso_ctx(P, i, ref_stride=1 if kind != "chb" else 1, cache=cache)
        tw = twin_for_target(P, i, ctx); head = tw["head"]; R = tw["R"]
        delta, qbar, qi = calibrate(head, None, tw["Fz"], i, R)
        d0, qbar0, qi0 = calibrate(ctx.glob, None, tw["Fz"], i, R)
        Zi = (X - ctx.mu) / ctx.sd
        keep = np.ones(len(ts), bool); keep[ts < ts[0] + 60.0 * T_MIN] = False
        m_twin = margin(head, Zi); m_raw = margin(ctx.glob, Zi)
        sig = lambda m: (1.0 / (1.0 + np.exp(-m))).astype(np.float32)
        r = {"id": p["id"], "tau": tw["tau"], "cv": tw["cv"], "n_eff": tw["n_eff"], "delta": delta, "qbar": qbar, "q_i": qi, "delta_raw": d0, "n_sz_first15": int((p["Fy"] == 1).sum()),
             "zs": {"ts": ts[keep], "y": y[keep], "m0": sig(m_raw)[keep], "twin": sig(m_twin)[keep], "cal": sig(m_twin + delta)[keep], "m0cal": sig(m_raw + d0)[keep], "ws": p["window_sec"]}}
        if kind == "chb":
            rec = sp_by[p["id"]]["T"][15]; r["parity_tau_same"] = bool(abs(rec["tau"] - tw["tau"]) < 1e-9 or (not np.isfinite(rec["tau"]) and not np.isfinite(tw["tau"])))
            r["parity_refit_maxdiff"] = float(np.abs(rec["refit"][:, 1] - 1.0 / (1.0 + np.exp(-m_twin))).max())
            r["parity_m0_maxdiff"] = float(np.abs(sp_by[p["id"]]["m0"][:, 1] - sig(m_raw)).max())
        # few-shot: the unchanged solver with the twin head as the base head
        pr = {"id": p["id"], "ts": ts, "y": y}; sp = E.patient_split(pr)
        if sp is not None:
            base = E.fit_m3(ctx, X, y, sp)
            from dataclasses import replace
            ctx2 = type(ctx)(ctx.mu, ctx.sd, head, ctx.anchor, ctx.n_ref); base2 = E.fit_m3(ctx2, X, y, sp)
            r["fs"] = {"stream": E.stream(ts[sp.test], y[sp.test], p["window_sec"], p["id"]), "m0": base["m0_tst"], "m3": base["m3_tst"], "t0": base2["m0_tst"], "t3": base2["m3_tst"], "gate_m3": base["gate"], "gate_t3": base2["gate"]}
            if kind != "chb":
                st = np.load(SZ / "res/scores" / SZ_REPS[kind] / f"{p['id']}.npz")
                r["fs"]["repro_m3"] = float(np.abs(base["m3_tst"] - st["single_m3_tst"]).max())
        else:
            res["skipped"][p["id"]] = E.skip_reason(pr)
        res["patients"][p["id"]] = r
        print(f"[{tag}] {p['id']}: tau {tw['tau']:g} n_eff {tw['n_eff']:.1f} delta {delta:+.2f} (raw-M0 delta {d0:+.2f})" + (f" parity tau {r['parity_tau_same']} refit {r['parity_refit_maxdiff']:.1e}" if kind == "chb" else "")
              + (f" gates M3 {r['fs']['gate_m3']} twin {r['fs']['gate_t3']}" if "fs" in r else " (no few-shot split)") + f" ({time.time() - t1:.0f}s, total {time.time() - t00:.0f}s)", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------ evaluation
def eval_zero_shot(res, ids, title):
    R = [res["patients"][i]["zs"] for i in ids]; S = [E.stream(z["ts"], z["y"], z["ws"], i) for z, i in zip(R, ids)]
    arms = {"M0 (raw)": "m0", "M0_twin_refit": "twin", "M0_twin_cal": "cal", "[exploratory] M0_cal (raw M0 + the same shift)": "m0cal"}
    C = {a: E.froc_curves(S, [z[k] for z in R]) for a, k in arms.items()}; W = E.boot_weights(len(ids))
    ev = {a: np.array([E.event_auroc(z["ts"], z["y"], z[k]) for z in R]) for a, k in arms.items()}; wa = {a: np.array([E.window_auroc(z["y"], z[k]) for z in R]) for a, k in arms.items()}
    md = [f"#### {title}: 0-shot, n = {len(ids)}", "", "| arm | valid-FROC <= 0.25 | <= 0.35 | <= 0.50 | event AUROC | window AUROC | tau 0.5: sens / FA mean / FA worst |", "|---|---|---|---|---|---|---|"]; out = {"n": len(ids)}
    for a, c in C.items():
        cells = []
        for b in E.BUDGETS:
            if a == "M0 (raw)":
                cells.append(f"{E.froc_stat(c, None, b):.3f}")
            else:
                r_ = E.paired_froc_ci(c, C["M0 (raw)"], b, W); cells.append(f"{r_['a']:.3f} ({r_['diff']:+.3f} [{r_['lo']:+.3f}, {r_['hi']:+.3f}]; drop {r_['n_drop']})"); out[f"{a}|{b}"] = r_
        if a == "M0 (raw)":
            e_, w_ = f"{np.nanmean(ev[a]):.3f}", f"{np.nanmean(wa[a]):.3f}"
        else:
            de, dw = E.paired_subject_bootstrap(ev[a], ev["M0 (raw)"]), E.paired_subject_bootstrap(wa[a], wa["M0 (raw)"]); out[f"{a}|event_auroc"] = de[:3]; e_, w_ = f"{np.nanmean(ev[a]):.3f} ({E.fmt_ci(de[:3])})", f"{np.nanmean(wa[a]):.3f} ({E.fmt_ci(dw[:3])})"
        f = c["fa"][:, E.J5]; out[f"{a}|fa_worst"] = float(f.max()); out[f"{a}|fa_mean"] = float(f.mean())
        md.append(f"| {a} | " + " | ".join(cells) + f" | {e_} | {w_} | {np.nanmean(c['sens'][:, E.J5]):.3f} / {f.mean():.2f} / {f.max():.2f} ({ids[int(np.argmax(f))]}) |")
    return md + [""], out


def eval_few_shot(res, ids, title):
    R = [res["patients"][i]["fs"] for i in ids]; S = [r["stream"] for r in R]
    arms = {"M0 (raw)": "m0", "M0 -> M3 (standard)": "m3", "M0_twin (base head only)": "t0", "M0_twin -> M3": "t3"}
    C = {a: E.froc_curves(S, [r[k] for r in R]) for a, k in arms.items()}
    CB = {"M0 -> M3 + B4 (standard)": E.froc_curves(S, [r["m3"] for r in R], fb_scores=[r["m0"] for r in R], k=2), "M0_twin -> M3 + B4": E.froc_curves(S, [r["t3"] for r in R], fb_scores=[r["t0"] for r in R], k=2)}
    W = E.boot_weights(len(ids)); out = {"n": len(ids)}
    md = [f"#### {title}: few-shot (test slices), n = {len(ids)}", "", "Valid-FROC sensitivity (difference vs standard M0 -> M3 [paired 95% CI]; for B4 rows vs standard M3 + B4):", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
    for a, c in C.items():
        cells = []
        for b in E.BUDGETS:
            if a == "M0 -> M3 (standard)":
                cells.append(f"{E.froc_stat(c, None, b):.3f}")
            else:
                r_ = E.paired_froc_ci(c, C["M0 -> M3 (standard)"], b, W); cells.append(f"{r_['a']:.3f} ({r_['diff']:+.3f} [{r_['lo']:+.3f}, {r_['hi']:+.3f}]; drop {r_['n_drop']})"); out[f"{a}|{b}"] = r_
        md.append(f"| {a} | " + " | ".join(cells) + " |")
    for a, c in CB.items():
        cells = []
        for b in E.BUDGETS:
            if a.startswith("M0 -> M3"):
                cells.append(f"{E.froc_stat(c, None, b):.3f}")
            else:
                r_ = E.paired_froc_ci(c, CB["M0 -> M3 + B4 (standard)"], b, W); cells.append(f"{r_['a']:.3f} ({r_['diff']:+.3f} [{r_['lo']:+.3f}, {r_['hi']:+.3f}]; drop {r_['n_drop']})"); out[f"{a}|{b}"] = r_
        md.append(f"| {a} | " + " | ".join(cells) + " |")
    md += ["", "tau = 0.5 (mean over patients):", "", "| arm | sens | FA/h mean | FA/h worst |", "|---|---|---|---|"]
    for a, c in {**C, **CB}.items():
        f = c["fa"][:, E.J5]; md.append(f"| {a} | {np.nanmean(c['sens'][:, E.J5]):.3f} | {f.mean():.3f} | {f.max():.2f} ({ids[int(np.argmax(f))]}) |")
    md += ["", f"Gate: standard M3 passed {sum(r['gate_m3'] for r in R)}/{len(R)}, twin M3 {sum(r['gate_t3'] for r in R)}/{len(R)}.", ""]
    return md, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohorts", nargs="+", default=["chb", "sz_jc", "sz_eeg"]); a = ap.parse_args()
    (OUT / "23b").mkdir(parents=True, exist_ok=True); md = ["# Probe 2: background-calibrated M0_twin and M0_twin -> M3 (scripts/23b_m0_twin_calibrated.py)", ""]; summ_ = {}
    for key in a.cohorts:
        f = OUT / "23b" / f"{key}.pkl"
        res = pickle.loads(f.read_bytes()) if f.exists() else run_cohort(key)
        if not f.exists():
            f.write_bytes(pickle.dumps(res))
        P = res["patients"]; ids = list(P); name = "CHB-MIT CBraMod [DESIGN]" if key == "chb" else f"SeizeIT2 {SZ_REPS[key]} [FRESH]"
        md += [f"## {name}", "", f"patients {len(ids)}; tau_sim chosen: " + ", ".join(f"{k}: {sum(1 for r in P.values() if r['tau'] == k)}" for k in TAU_GRID) + f"; targets with seizure windows inside their first 15 min: {sum(1 for r in P.values() if r['n_sz_first15'] > 0)}; delta (calibration shift, logit units) mean {np.mean([r['delta'] for r in P.values()]):+.2f}, range [{min(r['delta'] for r in P.values()):+.2f}, {max(r['delta'] for r in P.values()):+.2f}]", ""]
        if key == "chb":
            md += [f"Parity vs the sprint's stored M0_twin_refit (T = 15): tau identical for {sum(r['parity_tau_same'] for r in P.values())}/{len(P)}; max |refit prob diff| = {max(r['parity_refit_maxdiff'] for r in P.values()):.2e}; max |raw M0 prob diff| = {max(r['parity_m0_maxdiff'] for r in P.values()):.2e}.", ""]
            sub = {"all 23": ids, "17 with >= 4 events": [i for i in ids if "fs" in P[i]], "6 excluded (< 4 events)": [i for i in ids if "fs" not in P[i]]}
            for nm, sid in sub.items():
                m, s = eval_zero_shot(res, sid, f"{name}, {nm}"); md += m; summ_[f"{key}|zs|{nm}"] = s
            m, s = eval_few_shot(res, sub["17 with >= 4 events"], name + ", 17 patients"); md += m; summ_[f"{key}|fs"] = s
        else:
            fid = [i for i in ids if "fs" in P[i]]
            m, s = eval_zero_shot(res, fid, name + ", the 23 scorable patients"); md += m; summ_[f"{key}|zs"] = s
            m, s = eval_zero_shot(res, ids, name + ", all 25 locked patients (supplementary, not in the verdict)"); md += m; summ_[f"{key}|x25zs"] = s
            md += [f"M3 parity vs stored 20c: max |M3 - stored| = {max(P[i]['fs']['repro_m3'] for i in fid):.2e} (n = {len(fid)}).", ""]
            m, s = eval_few_shot(res, fid, name); md += m; summ_[f"{key}|fs"] = s
        (OUT / "23b_report.md").write_text("\n".join(md) + "\n"); (OUT / "23b_summary.json").write_text(json.dumps(summ_, indent=1, default=float))
    # verdict
    def zs_pass(s):
        return [b for b in (0.25, 0.5) if (r := s.get(f"M0_twin_cal|{b}")) and r["diff"] > 0 and r["lo"] > 0]
    def fs_pass(s):
        out = []
        for a_ in ("M0_twin -> M3", "M0_twin -> M3 + B4"):
            for b in (0.25, 0.5):
                r = s.get(f"{a_}|{b}")
                if r and r["diff"] > 0 and r["lo"] > 0:
                    out.append((a_, b))
        return out
    cells = {}
    for k, s in summ_.items():
        if "|zs" in k and not k.endswith("17 with >= 4 events") and not k.endswith("6 excluded (< 4 events)"):
            cells[k] = zs_pass(s)
        if k.endswith("|fs"):
            cells[k] = fs_pass(s)
    plan = {k: v for k, v in cells.items() if v}
    fresh = {k: v for k, v in plan.items() if k.startswith("sz_")}
    md += ["## Verdict against the pre-registered bar", "", *[f"- {k}: {v or 'no cell'}" for k, v in cells.items()],
           f"- Reading (A), the plan's bar as written (CHB-MIT or SeizeIT2, (i) or (ii)): **{'PASS' if plan else 'FAIL'}** ({list(plan) or 'none'})",
           f"- Reading (B), fresh cohort SeizeIT2 only: **{'PASS' if fresh else 'FAIL'}** ({list(fresh) or 'none'})", ""]
    (OUT / "23b_report.md").write_text("\n".join(md) + "\n"); (OUT / "23b_summary.json").write_text(json.dumps({**summ_, "verdict": {"A": bool(plan), "B": bool(fresh)}}, indent=1, default=float)); print("\n".join(md[-6:]))


if __name__ == "__main__":
    main()
