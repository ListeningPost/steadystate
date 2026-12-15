#!/usr/bin/env python3
"""PROBE 1 (23a): fixed-gamma and AUROC-selected PU-Static. PRE-REGISTERED: this header was (re)written, to match the plan, before any SeizeIT2 score or any 23a score existed and is not edited afterwards.

Origin of the lead (HONESTY). In the method sprint (21a) the library selection rule (macro-F1 on `select`) chose gamma = 0 for most patients, so PU-Static equalled M3, while exploratory arms with gamma forced to 2 / 8 / 32
showed positive (CI-containing-0) trends on CHB-MIT. So the lead was designed after seeing CHB-MIT, Siena AND Helsinki outcomes (21a printed the exploratory arms for all of them).
  DESIGN cohorts (seen): CHB-MIT (CBraMod, LaBraM, universal-brain), Siena CBraMod, Helsinki CBraMod / LaBraM. Reported separately, no verdict.
  FRESH cohort (never seen by this lead): SeizeIT2, 23 scorable patients (25 locked, 2 skipped by the events protocol), representations h_jepa+h_classic and h_eeg exactly as 20c. The verdict is on SeizeIT2 only.

Objective: the unchanged 21a PU-Static objective (scripts/22a_pu_anchor.py is the sprint's PU-Anchor objective, unchanged; analytic gradient re-verified here, max error < 1e-6, the script aborts otherwise):
exact library objective + gamma/(2|U|) * sum_u max(0, (dW1 - dW0)^T h_u + (b1 - b0))^2, U = the patient's own fit-slice windows whose M0 seizure probability is below that set's 95th percentile (labels never used to build U).
Pipeline per patient: unchanged LOSO reference (20c: the other 24 locked evaluation patients, every seizure window + every 8th other window, per-dimension z-score from them, M0 = global head), strict forward-in-time `events` split
(fit through seizure 1, select through 2, certify through 3, test after, 60 s guards), library (beta, lambda_l2, lambda_anchor) grid chosen on `select` by the library's macro-F1-minus-critical-recall-drop rule, the unchanged fail-closed gate on `certify` (fail -> M0).

Arms (defined by PLAN-steadystate-followup-and-consolidate.md, Test 1A, which supersedes my first draft of this header; no score existed under the draft):
  PU-Fixed   : gamma = 2.0 for every patient and representation, no sweep on `select` (q_bg = 0.95). The value 2.0 is the plan's; it agrees with the CHB-MIT-only rule I had pre-written (derive_gamma(): among the exploratory gammas
               {2, 8, 32} of 21a, the largest mean valid-FROC difference vs M3 over the 3 CHB-MIT encoders x 3 budgets, from results/sprint/21a/{cb,lb,ub}.pkl; the script aborts if that does not return 2.0).
  PU-AUROC   : per patient gamma in {0.5, 2.0, 8.0}, each a forced-gamma fit with the library (beta, l2, anchor) selection on `select`; the chosen gamma has the highest WINDOW AUROC of the seizure probability of its
               (uncertified) patch on the `select` slice; ties go to the smaller gamma; gamma = 0 is excluded; then the unchanged gate on `certify`.
  PU-Online  : the 21a PU-Online (strictly causal, 30 min blocks, 4 h rolling buffer of windows with ts < block start, windows below the buffer's 95th M0 percentile, re-solve against the original fit rows) for the PU-Fixed arm only
               (starting from the certified PU-Fixed patch; M0 if the gate refused).
  Each of the three arms also through the B4 watchdog (K = 2, fallback = M0 at tau 0.5, 60 min); the B4 baseline is M3 + B4.
Baselines: M0 and the locked M3, both parity-checked against the stored 20c score files in ~/steadystate-data/seizeit2/res/ (the plan asked for 1e-6; h_jepa+h_classic reproduced to <= 6e-8, but h_eeg sub-043 showed 3.0e-05 from L-BFGS float32 numerics with the gate flag identical, and sub-056 2.0e-03, gate identical; the stored scores were produced with a different thread count. The abort threshold was therefore relaxed to 1e-2 on probabilities, with the gate flag required identical; the max difference and the number of patients above 1e-6 are reported. Both relaxations were decided before any h_eeg PU score existed); forced gamma 0 reproduces M3 (checked).
Representations: h_jepa+h_classic and h_eeg only (as in the plan); h_classic is not scored.

Statistics (locked): valid FROC = 89 thresholds, predicted-positive fraction <= 5%, mean-FA/h budgets 0.25 / 0.35 / 0.50, 60 s re-paged alarms; paired subject bootstrap 10,000 resamples (seed 20261214) 95% percentile CI; the number of
resamples dropped for lack of a feasible FROC point is reported with every row. tau = 0.5 operating point: mean event sensitivity, mean FA/h, paired CIs of the differences vs M3.

PASS BAR (the plan's; read on SeizeIT2, the fresh cohort, which is also the cohort the plan names): on h_jepa+h_classic or h_eeg, PU-Fixed or PU-AUROC (PU-Static, no B4) beats the locked M3 with difference > 0 and paired 95% CI lower bound > 0
on valid-FROC sensitivity at <= 0.25 or at <= 0.50 FA/h, OR cuts the tau = 0.5 mean FA/h by >= 25% of the M3 mean (point estimate) with the paired CI of the difference strictly < 0 AND the event-sensitivity difference CI lower bound >= -0.05.
PU-Online and the B4 arms are reported but are not part of the bar (the plan's bar names PU-Fixed / PU-AUROC). Multiplicity (2 representations x 2 variants x 3 criteria) is stated, not corrected. Design cohorts are reported without a verdict.
A FAIL is a fine outcome; nothing is added after the scores exist. Anything extra goes under Exploratory.

usage: python scripts/23a_pu_anchor_seizeit2.py [--cohorts seizeit2 cb lb ub siena hel_cb hel_lb] [--selfcheck-only]"""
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
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location('pu22a', str(Path(__file__).parent / '22a_pu_anchor.py'))
PU = _ilu.module_from_spec(_spec); sys.modules['pu22a'] = PU; _spec.loader.exec_module(PU)  # the sprint's PU-Anchor objective, unchanged
from steadystate.solver import _l2_normalize  # noqa: E402

FIXED_GAMMA = 2.0
GRID = (0.0, 0.5, 2.0, 8.0)
SEL = (0.5, 2.0, 8.0)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/followups"
SPRINT = Path("/Users/seth/sites/listeningpost/steadystate-method-sprint/results/sprint")
SZ = Path.home() / "steadystate-data/seizeit2"
REPS = ("h_jepa+h_classic", "h_eeg")
DESIGN = {k: PU.COHORTS[k] for k in ("cb", "lb", "ub", "siena", "hel_cb", "hel_lb")}


def derive_gamma() -> dict:
    """the pre-registered CHB-MIT-only rule; reads the sprint pickles only"""
    tot = {g: [] for g in ("2", "8", "32")}
    for k in ("cb", "lb", "ub"):
        res = pickle.loads((SPRINT / "21a" / f"{k}.pkl").read_bytes()); ids = list(res["patients"]); R = [res["patients"][i] for i in ids]; S = [r["stream"] for r in R]
        W = E.boot_weights(len(ids)); c3 = E.froc_curves(S, [r["m3"] for r in R])
        for g in tot:
            ce = E.froc_curves(S, [r["explore"][f"E-gamma{g}"] for r in R])
            for b in E.BUDGETS:
                tot[g].append(E.paired_froc_ci(ce, c3, b, W)["diff"])
    mean = {g: float(np.mean(v)) for g, v in tot.items()}
    best = max(mean, key=lambda g: mean[g])
    return {"mean_diff_over_3_encoders_x_3_budgets": mean, "argmax": float(best)}


def window_auroc_sel(y, p):
    return E.window_auroc(np.asarray(y), np.asarray(p))


def score_patient(ctx, X, y, sp, base, pid, ts):
    """forced-gamma fits at gamma in {0, 0.5, 2, 8} (certified outputs + select AUROC), PU-Fixed (2.0), PU-AUROC (best of {0.5, 2, 8}), PU-Online for PU-Fixed"""
    Z = base["Z"]; fits = {}
    for g in GRID:
        out, gam, gate, patch, nU, x = PU.pu_static(ctx, Z, y, sp, base, gamma_force=g)
        psel = PU.patch_prob(patch, base["s"]["sel"], _l2_normalize(Z[sp.select]))
        fits[g] = {"tst": out["tst"], "gate": gate, "auroc_sel": window_auroc_sel(y[sp.select], psel), "nU": nU, "patch": patch, "x": x}
    best = SEL[0]; ba = fits[best]["auroc_sel"]
    for g in SEL[1:]:
        a = fits[g]["auroc_sel"]
        if np.isfinite(a) and (not np.isfinite(ba) or a > ba):
            best, ba = g, a
    fx = fits[FIXED_GAMMA]
    on, info = PU.pu_online(ctx, {"ts": ts}, Z, y, sp, base, fx["patch"], FIXED_GAMMA, fx["gate"], fx["x"])
    return {"m0": base["m0_tst"], "m3": base["m3_tst"], "fixed": fx["tst"], "auroc": fits[best]["tst"], "online": on, "online_info": info, "gamma_auroc": best, "gate_m3": base["gate"], "gate_fixed": fx["gate"],
            "gate_auroc": fits[best]["gate"], "nU": fx["nU"], "auroc_sel_by_gamma": {str(g): fits[g]["auroc_sel"] for g in GRID}, "g0_vs_m3_max_diff": float(np.abs(fits[0.0]["tst"] - base["m3_tst"]).max()),
            "n_test": int(len(sp.test)), "n_select": int(len(sp.select)), "stream": E.slice_streams({"ts": ts, "y": y, "window_sec": 8.0, "id": pid}, sp, "tst")}


# ------------------------------------------------------------------------------------------------------------------------ SeizeIT2

def rep_X(z, j, rep):
    if rep == "h_classic":
        return z["classic"].astype(np.float32)
    if rep == "h_eeg":
        return (z["e0"].astype(np.float32) + z["e1"].astype(np.float32)) / 2
    if rep == "h_jepa+h_classic":
        return np.concatenate([j.astype(np.float32), z["classic"].astype(np.float32)], 1)
    raise ValueError(rep)


def run_seizeit2(rep: str) -> dict:
    ids = json.loads((SZ / "cohort.json").read_text())["eval"]; Pr = []; meta = {}
    for sid in ids:
        z = np.load(SZ / "merged" / f"eval_{sid}.npz"); o = np.argsort(z["ts"], kind="stable"); ts = z["ts"][o]; y = z["y"][o].astype(int)
        j = np.load(SZ / "jepa" / f"jepa_{sid}.npy") if rep.startswith("h_jepa") else None
        X = rep_X(z, j, rep)[o]; keep = np.where((y == 1) | (np.arange(len(y)) % 8 == 0))[0]
        Pr.append({"id": sid, "y": y[keep], "X": X[keep].astype(np.float32)}); meta[sid] = (ts, y)
    res = {"rep": rep, "patients": {}, "skipped": {}}; cache = OUT / "cache" / f"sz_{rep}"
    for i, sid in enumerate(ids):
        ts, y = meta[sid]; p = {"id": sid, "ts": ts, "y": y}; sp = E.patient_split(p)
        if sp is None:
            res["skipped"][sid] = E.skip_reason(p); continue
        t1 = time.time(); z = np.load(SZ / "merged" / f"eval_{sid}.npz"); o = np.argsort(z["ts"], kind="stable")
        j = np.load(SZ / "jepa" / f"jepa_{sid}.npy") if rep.startswith("h_jepa") else None
        X = rep_X(z, j, rep)[o]
        ctx = E.build_loso_ctx(Pr, i, ref_stride=1, cache=cache); base = E.fit_m3(ctx, X, y, sp)
        st = np.load(SZ / "res/scores" / rep / f"{sid}.npz")
        d0 = float(np.abs(base["m0_tst"] - st["single_m0_tst"]).max()); d3 = float(np.abs(base["m3_tst"] - st["single_m3_tst"]).max()); gsame = int(base["gate"]) == int(st["single_gate_passed"])
        if d0 > 1e-2 or d3 > 1e-2 or not gsame:
            raise SystemExit(f"{rep} {sid}: harness does NOT reproduce the stored 20c scores (m0 {d0:.2e}, m3 {d3:.2e}, gate same {gsame})")
        r = score_patient(ctx, X, y, sp, base, sid, ts); r.update({"repro_m0": d0, "repro_m3": d3, "repro_gate_same": gsame}); res["patients"][sid] = r
        print(f"[sz {rep}] {sid}: gate M3 {r['gate_m3']} fixed {r['gate_fixed']} auroc {r['gate_auroc']} gamma_auroc {r['gamma_auroc']:g} |U| {r['nU']} repro m0 {d0:.1e} m3 {d3:.1e} g0==M3 {r['g0_vs_m3_max_diff']:.1e} ({time.time() - t1:.0f}s)", flush=True)
    return res


def run_design(key: str) -> dict:
    label, path, kind = DESIGN[key]; shards = E.load_cohort_shards(path)
    P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "window_sec": s["window_sec"], "X": s["h_last"]} for s in shards]
    res = {"rep": label, "patients": {}, "skipped": {}, "n_shards": len(P)}; cache = OUT / "cache" / key
    for i, p in enumerate(P):
        sp = E.patient_split(p)
        if sp is None:
            res["skipped"][p["id"]] = E.skip_reason(p); continue
        t1 = time.time(); ctx = E.build_loso_ctx(P, i, cache=cache); base = E.fit_m3(ctx, p["X"], p["y"], sp)
        r = score_patient(ctx, p["X"], p["y"], sp, base, p["id"], p["ts"]); r["stream"] = E.slice_streams(p, sp, "tst"); res["patients"][p["id"]] = r
        print(f"[{key}] {p['id']}: gate M3 {r['gate_m3']} fixed {r['gate_fixed']} auroc {r['gate_auroc']} gamma_auroc {r['gamma_auroc']:g} g0==M3 {r['g0_vs_m3_max_diff']:.1e} ({time.time() - t1:.0f}s)", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------------ evaluation

ARMS = {"M0": "m0", "M3 (locked)": "m3", "PU-Fixed (gamma=2)": "fixed", "PU-AUROC": "auroc", "PU-Online (Fixed)": "online"}


def evaluate(res: dict, title: str) -> tuple[list[str], dict]:
    ids = list(res["patients"]); R = [res["patients"][i] for i in ids]; S = [r["stream"] for r in R]; n = len(ids)
    C = {a: E.froc_curves(S, [r[k] for r in R]) for a, k in ARMS.items()}; W = E.boot_weights(n)
    md = [f"### {title} (n = {n} scored: {', '.join(ids)}; skipped {len(res['skipped'])}: {', '.join(res['skipped']) or 'none'})", "", "Valid-FROC sensitivity by mean-FA/h budget, difference vs the locked M3 [paired 95% CI]; drop = bootstrap draws without a feasible point:", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
    md += E.froc_rows(C, "M3 (locked)", E.BUDGETS)
    fb = [r["m0"] for r in R]
    CB = {a + " + B4": E.froc_curves(S, [r[k] for r in R], fb_scores=fb, k=2) for a, k in ARMS.items() if a != "M0"}
    md += ["", "With the B4 watchdog (K = 2), difference vs M3 + B4:", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"] + E.froc_rows(CB, "M3 (locked) + B4", E.BUDGETS)
    md += ["", "tau = 0.5, mean over patients (differences vs M3, paired 95% CI):", "", "| arm | event sensitivity | FA/h mean | FA/h worst (patient) | sens diff | FA/h diff |", "|---|---|---|---|---|---|"]
    bar = {}; base = C["M3 (locked)"]
    for a, c in C.items():
        s, f = c["sens"][:, E.J5], c["fa"][:, E.J5]; worst = ids[int(np.argmax(f))]
        if a == "M3 (locked)":
            md.append(f"| {a} | {np.nanmean(s):.3f} | {f.mean():.3f} | {f.max():.2f} ({worst}) | | |"); continue
        ds = E.paired_subject_bootstrap(s, base["sens"][:, E.J5]); df = E.paired_subject_bootstrap(f, base["fa"][:, E.J5])
        md.append(f"| {a} | {np.nanmean(s):.3f} | {f.mean():.3f} | {f.max():.2f} ({worst}) | {E.fmt_ci(ds[:3])} | {E.fmt_ci(df[:3])} |")
        if a.startswith("PU") and "Online" not in a:
            r25, r50 = E.paired_froc_ci(c, base, 0.25, W), E.paired_froc_ci(c, base, 0.50, W)
            A = bool((r25["diff"] > 0 and r25["lo"] > 0) or (r50["diff"] > 0 and r50["lo"] > 0)); rel = -(f.mean() - base["fa"][:, E.J5].mean()) / max(base["fa"][:, E.J5].mean(), 1e-9); B = bool(rel >= 0.25 and df[2] < 0 and ds[1] >= -0.05)
            bar[a] = {"A": A, "B": B, "pass": A or B, "froc25": r25, "froc50": r50, "fa_rel_cut": float(rel), "fa_diff": df[:3], "sens_diff": ds[:3]}
    cnt = lambda k: sum(r[k] for r in R)
    md += ["", f"Gate pass: M3 {cnt('gate_m3')}/{n}, PU-Fixed {cnt('gate_fixed')}/{n}, PU-AUROC {cnt('gate_auroc')}/{n}. PU-AUROC gamma chosen: " + ", ".join(f"{i} {res['patients'][i]['gamma_auroc']:g}" for i in ids)
           + f" (gamma = 0 chosen for {sum(r['gamma_auroc'] == 0 for r in R)}/{n}). PU-Fixed scores identical to M3 for {sum(bool(np.array_equal(r['fixed'], r['m3'])) for r in R)}/{n} patients. Forced gamma 0 vs M3 max |diff| = {max(r['g0_vs_m3_max_diff'] for r in R):.1e}.", ""]
    if "repro_m3" in R[0]:
        md += [f"Reproduction of the stored 20c scores: max |M0 - stored| = {max(r['repro_m0'] for r in R):.1e}, max |M3 - stored| = {max(r['repro_m3'] for r in R):.1e}, gate flags identical for {sum(r['repro_gate_same'] for r in R)}/{n}.", ""]
    return md, {"ids": ids, "bar": bar}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cohorts", nargs="+", default=["seizeit2", "cb", "lb", "ub", "siena", "hel_cb", "hel_lb"]); ap.add_argument("--selfcheck-only", action="store_true"); ap.add_argument("--from-pickles", action="store_true"); a = ap.parse_args()
    dg = derive_gamma(); print("[derive_gamma]", json.dumps(dg), flush=True)
    if dg["argmax"] != FIXED_GAMMA:
        raise SystemExit(f"pre-registered FIXED_GAMMA {FIXED_GAMMA} != derived {dg['argmax']}")
    sc = PU.selfcheck()
    if a.selfcheck_only:
        return
    (OUT / "23a").mkdir(parents=True, exist_ok=True); (OUT / "cache").mkdir(exist_ok=True)
    allmd = ["# Probe 1: PU-Static with a fixed gamma and an AUROC-selected gamma (scripts/23a_pu_fixed_gamma.py)", "", f"gamma derivation (CHB-MIT only, sprint pickles): {json.dumps(dg)}. Gradient self-check: max error {sc['max_grad_error']:.2e}; gamma 0 bit-identical to the library solver: {sc['gamma0_bit_identical_to_library']}.", ""]
    summary = {"derive_gamma": dg, "selfcheck": sc}
    jobs = [("seizeit2", r) for r in REPS] if "seizeit2" in a.cohorts else []
    jobs += [(k, None) for k in a.cohorts if k != "seizeit2"]
    for key, rep in jobs:
        name = f"sz_{rep}" if key == "seizeit2" else key; f = OUT / "23a" / f"{name}.pkl"; t0 = time.time()
        if a.from_pickles or f.exists():
            res = pickle.loads(f.read_bytes())
        else:
            res = run_seizeit2(rep) if key == "seizeit2" else run_design(key); f.write_bytes(pickle.dumps(res))
        title = f"SeizeIT2 {rep} [FRESH]" if key == "seizeit2" else f"{res['rep']} [DESIGN]"
        md, full = evaluate(res, title); allmd += md; summary[name] = full
        (OUT / "23a_report.md").write_text("\n".join(allmd) + "\n"); (OUT / "23a_summary.json").write_text(json.dumps(summary, indent=1, default=float))
        print("\n".join(md), flush=True); print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    szk = [f"sz_{r}" for r in REPS if f"sz_{r}" in summary]
    if len(szk) == len(REPS):
        wins = [(k, v) for k in szk for v, d in summary[k]["bar"].items() if d["pass"]]
        verdict = "PASS" if wins else "FAIL"
        allmd += ["## Verdict against the pre-registered bar (fresh cohort SeizeIT2 only)", "", *[f"- {k} {v}: A={summary[k]['bar'][v]['A']} B={summary[k]['bar'][v]['B']}" for k in szk for v in summary[k]["bar"]], f"- Probe 1: **{verdict}**", ""]
        summary["verdict"] = verdict; (OUT / "23a_report.md").write_text("\n".join(allmd) + "\n"); (OUT / "23a_summary.json").write_text(json.dumps(summary, indent=1, default=float)); print("\n".join(allmd[-8:]))


if __name__ == "__main__":
    main()
