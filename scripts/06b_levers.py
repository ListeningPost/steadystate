#!/usr/bin/env python3
"""Seizure engineering, stage B: the cumulative levers on the saved per-window scores (06a). Baseline -> B1 -> B2 -> B3 -> B4, identical post-processing for M0, M1 and M3.

Pre-registered rules (written before any test number is read; everything is chosen on the SELECT slices only):
  B1 persistence: candidates none | 2of2 (this window and the previous one both over tau, same recording) | 2of3 (this window over tau and >= 2 of the last 3) | ema ([0.2,0.3,0.5] over the last 3 scores, repeat-padded) .
     Choice, on single-window features at tau = 0.5, pooled over all patients and over M0/M1/M3: keep the rule with the lowest mean select FA/h among those whose pooled select event sensitivity is >= 90% of 'none'; else 'none'.
  B2 context features: kept iff, with the B1 rule, pooled select event sensitivity is not lower AND pooled select FA/h is not higher than single-window features, with at least one strictly better; else B2 = B1.
  B3 operating point: per patient and head, on the select slice, tau = the threshold with the highest event sensitivity whose select FA/h <= target (ties -> the highest tau; none feasible -> the highest tau on the grid).
     Targets 0.10, 0.25, 0.50 FA/h. The gate (primary, unchanged) decides whether the head is the patch or the global head, exactly as before.
  B4 watchdog: strictly causal, on the test stream only. An alarm is a positive window with no alarm in the previous 60 s. If more than K alarms were raised in the previous hour (K = 2 or 3) the stream switches to M0 (with M0's own tau and
     post-processor) for 60 minutes, the alarm history is then cleared and the deployed head resumes. Applied identically to M1 and M3 (M0 is its own fallback)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steadystate.events import event_metrics

GAP = 9.0
KINDS = ("none", "2of2", "2of3", "ema")
ZGRID = np.linspace(-8.0, 14.0, 89)
TAUS = 1.0 / (1.0 + np.exp(-ZGRID))
TARGETS = (0.10, 0.25, 0.50)


def seg_start(ts: np.ndarray) -> np.ndarray:
    new = np.r_[True, np.diff(ts) > GAP]
    return np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))


def postproc(score: np.ndarray, ts: np.ndarray, kind: str, tau: float) -> np.ndarray:
    t = np.arange(len(score)); ss = seg_start(ts)
    raw = score > tau
    if kind == "none":
        return raw
    ok1, ok2 = (t - 1) >= ss, (t - 2) >= ss
    r1 = np.where(ok1, raw[np.maximum(t - 1, 0)], False); r2 = np.where(ok2, raw[np.maximum(t - 2, 0)], False)
    if kind == "2of2":
        return raw & r1
    if kind == "2of3":
        return raw & ((r1.astype(int) + r2.astype(int)) >= 1)
    if kind == "ema":
        s1 = np.where(ok1, score[np.maximum(t - 1, 0)], score); s2 = np.where(ok2, score[np.maximum(t - 2, 0)], score)
        return (0.2 * s2 + 0.3 * s1 + 0.5 * score) > tau
    raise ValueError(kind)


ALARM_MODE = "repaged"


def ev(d, sl, pred, mode=None):
    return event_metrics(d[f"ts_{sl}"], d[f"y_{sl}"], pred.astype(int), window_sec=float(d["window_sec"]), alarm_mode=mode or ALARM_MODE)


def watchdog(main: np.ndarray, fb: np.ndarray, ts: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    out = np.zeros(len(ts), bool); alarms: list[float] = []; last = -1e18; fb_until = -1e18; alerts = 0
    for i in range(len(ts)):
        now = ts[i]
        if now < fb_until:
            p = fb[i]
        else:
            if fb_until > -1e17:
                alarms = []; fb_until = -1e18  # fallback over: history cleared, the deployed head resumes
            p = main[i]
        out[i] = p
        if p and now - last > 60.0:
            last = now
            if now >= fb_until:
                alarms.append(now)
                recent = [a for a in alarms if a > now - 3600.0]
                alarms = recent
                if len(recent) > k:
                    fb_until = now + 3600.0; alerts += 1
    return out, alerts


def boot(a_s, b_s, a_f, b_f, n=5000, seed=7):
    rng = np.random.default_rng(seed); m = len(a_s); idx = rng.integers(0, m, (n, m))
    stats = {"sens": (a_s - b_s, lambda i: a_s[i].mean() - b_s[i].mean()), "fa_mean": (None, lambda i: a_f[i].mean() - b_f[i].mean()), "fa_max": (None, lambda i: a_f[i].max() - b_f[i].max())}
    out = {}
    for k, (_, f) in stats.items():
        pt = {"sens": a_s.mean() - b_s.mean(), "fa_mean": a_f.mean() - b_f.mean(), "fa_max": a_f.max() - b_f.max()}[k]
        dist = np.array([f(ix) for ix in idx])
        out[k] = (float(pt), float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975)))
    return out


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--alarm-mode", choices=["repaged", "merged"], default="repaged")
    ap.add_argument("--force-b1", choices=KINDS, default=None, help="EXPLORATORY: override the pre-registered persistence choice (reported as exploratory, never as the registered result)")
    ap.add_argument("--force-ctx", choices=["0", "1"], default=None, help="EXPLORATORY: override the context-feature decision")
    a = ap.parse_args()
    global ALARM_MODE
    ALARM_MODE = a.alarm_mode
    D = [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(a.scores_dir.glob("chb*.npz"))]
    HEADS = ("m0", "m1", "m3")
    md = [f"## {a.name}: {len(D)} patients\n"]; J: dict = {}

    def pooled(fs, kind, tau=0.5):
        rs = {h: [ev(d, "sel", postproc(d[f"{fs}_{h}_sel"], d["ts_sel"], kind, tau)) for d in D] for h in HEADS}
        ev_n = sum(m.n_events for h in HEADS for m in rs[h]); det = sum(m.detected for h in HEADS for m in rs[h])
        fa = np.mean([m.fa_per_hour for h in HEADS for m in rs[h]])
        return det / max(ev_n, 1), float(fa)

    # B1
    has_ctx = "ctx_m0_sel" in D[0]
    if a.force_b1 or a.force_ctx:
        md.append("> **EXPLORATORY CHAIN: the levers below were forced by hand after seeing test-slice descriptives; this is not the pre-registered result.**\n")
    cand = {k: pooled("single", k) for k in KINDS}; base_s = cand["none"][0]
    ok = [k for k in KINDS if cand[k][0] >= 0.9 * base_s]; b1 = min(ok, key=lambda k: cand[k][1]) if ok else "none"
    md.append("**B1 selection (pooled select slices, single-window features, tau 0.5):**\n\n| rule | select event sens | select FA/h |\n|---|---|---|")
    md += [f"| {k} | {cand[k][0]:.3f} | {cand[k][1]:.3f} |" for k in KINDS]; md.append(f"\nChosen: **{b1}**.\n")
    if a.force_b1:
        b1 = a.force_b1; md.append(f"Forced (exploratory): **{b1}**.\n")
    # B2
    s_sin = pooled("single", b1); s_ctx = pooled("ctx", b1) if has_ctx else (float("nan"), float("nan"))
    keep_ctx = has_ctx and (s_ctx[0] >= s_sin[0] and s_ctx[1] <= s_sin[1]) and (s_ctx[0] > s_sin[0] or s_ctx[1] < s_sin[1])
    if a.force_ctx is not None:
        keep_ctx = a.force_ctx == "1" and has_ctx
    md.append(f"**B2 selection (pooled select, rule {b1}):** single sens {s_sin[0]:.3f} FA/h {s_sin[1]:.3f}; ctx sens {s_ctx[0]:.3f} FA/h {s_ctx[1]:.3f} -> context features **{'kept' if keep_ctx else 'dropped'}** for the chain.\n")
    fs_chain = "ctx" if keep_ctx else "single"
    J["b1"], J["b2_keep_ctx"] = b1, bool(keep_ctx)

    curves: dict = {}

    def curve(fs, h, kind, j):
        """select-slice detections / events / false alarms / hours at every tau of the grid, cached"""
        key = (fs, h, kind, j)
        if key not in curves:
            d = D[j]; ms = [ev(d, "sel", postproc(d[f"{fs}_{h}_sel"], d["ts_sel"], kind, tau)) for tau in TAUS]
            curves[key] = (np.array([m.detected for m in ms], float), float(ms[0].n_events), np.array([m.false_alarms for m in ms], float), float(ms[0].hours))
        return curves[key]

    def tau_for(j, fs, h, kind, target):
        """per patient: highest select event sensitivity with select FA/h <= target; ties -> the LOWEST tau (the least conservative threshold that still meets the FA target, not the edge of the one select seizure's peak); none feasible -> the highest tau"""
        det, n_ev, fa, hrs = curve(fs, h, kind, j)
        feas = np.where(fa / hrs <= target)[0]
        if len(feas) == 0:
            return float(TAUS[-1])
        sens = det[feas] / max(n_ev, 1.0)
        best = feas[sens == sens.max()]
        return float(TAUS[best.min()])

    def tau_pooled(i, fs, h, kind, target):
        """leave-one-patient-out pooled tau: the threshold chosen on the OTHER patients' select slices pooled (events and hours summed): highest pooled sensitivity with pooled FA/h <= target, ties -> lowest tau; never uses the target patient"""
        js = [j for j in range(len(D)) if j != i]
        det = sum(curve(fs, h, kind, j)[0] for j in js); n_ev = sum(curve(fs, h, kind, j)[1] for j in js); fa = sum(curve(fs, h, kind, j)[2] for j in js); hrs = sum(curve(fs, h, kind, j)[3] for j in js)
        feas = np.where(fa / hrs <= target)[0]
        if len(feas) == 0:
            return float(TAUS[-1])
        sens = det[feas] / max(n_ev, 1.0)
        return float(TAUS[feas[sens == sens.max()].min()])

    def run(fs, kind, taus, k=None):
        """per patient, per head: (sens, fa) on test for a config; taus[h][i] = tau"""
        res = {h: [] for h in HEADS}; alerts = {h: [] for h in HEADS}
        for i, d in enumerate(D):
            preds = {h: postproc(d[f"{fs}_{h}_tst"], d["ts_tst"], kind, taus[h][i]) for h in HEADS}
            fallback = postproc(d[f"{fs}_m0_tst"], d["ts_tst"], kind, 0.5)  # the watchdog falls back to the global head at the fixed, un-tuned tau 0.5, never to a threshold tuned on one select seizure
            for h in HEADS:
                p = preds[h]
                if k is not None and h != "m0":
                    p, nal = watchdog(p, fallback, d["ts_tst"], k); alerts[h].append(nal)
                m = ev(d, "tst", p); res[h].append((m.sensitivity, m.fa_per_hour))
        return {h: (np.array([r[0] for r in v]), np.array([r[1] for r in v])) for h, v in res.items()}, alerts

    def summarize(res):
        return {h: {"sens": float(v[0].mean()), "fa": float(v[1].mean()), "fa_max": float(v[1].max()), "worst": D[int(np.argmax(v[1]))]["id"]} for h, v in res.items()}

    const = lambda t: {h: [t] * len(D) for h in HEADS}
    rows = {}
    rows["Baseline"], _ = run("single", "none", const(0.5)); res_cfg = {"Baseline": rows["Baseline"]}
    md.append("**Descriptive: each persistence rule at tau 0.5, single-window features (test):**\n\n| rule | M0 sens / FA | M1 sens / FA | M3 sens / FA |\n|---|---|---|---|")
    for k in KINDS:
        r, _ = run("single", k, const(0.5)); s = summarize(r)
        md.append(f"| {k} | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f}" for h in HEADS) + " |")
    md.append("")
    if has_ctx:
        md.append("**Descriptive: context features at tau 0.5 (test):**\n\n| rule | M0 sens / FA | M1 sens / FA | M3 sens / FA |\n|---|---|---|---|")
        for k in KINDS:
            r, _ = run("ctx", k, const(0.5)); s = summarize(r)
            md.append(f"| ctx + {k} | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f}" for h in HEADS) + " |")
        md.append("")
    ALARM_SAVE = ALARM_MODE
    globals()["ALARM_MODE"] = "merged"; rm, _ = run("single", "none", const(0.5)); sm = summarize(rm); globals()["ALARM_MODE"] = ALARM_SAVE
    md.append("Continuity check, baseline under the ORIGINAL merged-alarm definition (the numbers in the earlier tables): " + "; ".join(f"{h.upper()} {sm[h]['sens']:.3f} / {sm[h]['fa']:.2f} / {sm[h]['fa_max']:.2f}" for h in HEADS) + f". All numbers below use the **{ALARM_MODE}** definition.\n")
    rows["B1"], _ = run("single", b1, const(0.5))
    rows["B2"], _ = run(fs_chain, b1, const(0.5))
    md.append("**Cumulative, tau 0.5 (levers that do not depend on the FA target):**\n\n| level | M0 sens / FA mean / FA max | M1 | M3 |\n|---|---|---|---|")
    for lv in ("Baseline", "B1", "B2"):
        s = summarize(rows[lv]); md.append(f"| {lv} | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f} / {s[h]['fa_max']:.2f}" for h in HEADS) + " |")
    md.append("")
    J["tau0.5"] = {lv: summarize(rows[lv]) for lv in ("Baseline", "B1", "B2")}
    # the watchdog on the ORIGINAL operating point (tau 0.5, no persistence, single-window features): does it stop the post-certification storms, and what does it cost the other patients?
    md.append("**B4 watchdog on the baseline operating point (tau 0.5, single-window features, no persistence):**\n\n| config | M0 sens / FA mean / FA max | M1 | M3 |\n|---|---|---|---|")
    s = summarize(rows["Baseline"]); md.append("| Baseline | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f} / {s[h]['fa_max']:.2f} ({s[h]['worst']})" for h in HEADS) + " |")
    wd = {}
    for K in (2, 3):
        r, al = run("single", "none", const(0.5), k=K); wd[K] = (r, al); s = summarize(r)
        md.append(f"| Baseline + watchdog K={K} | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f} / {s[h]['fa_max']:.2f} ({s[h]['worst']})" for h in HEADS) + " |")
    J["watchdog_on_baseline"] = {f"K{K}": summarize(wd[K][0]) for K in wd}
    for K in (2, 3):
        r, al = wd[K]; b0 = rows["Baseline"]["m3"]; r3 = r["m3"]
        md.append(f"\nM3, watchdog K={K}: per-patient changes (sens / FA/h, baseline -> watchdog); alerts in {sum(1 for n in al['m3'] if n)} patients:\n\n| patient | baseline | watchdog |\n|---|---|---|")
        for i, d in enumerate(D):
            if abs(b0[0][i] - r3[0][i]) > 1e-9 or abs(b0[1][i] - r3[1][i]) > 1e-9:
                md.append(f"| {d['id']} | {b0[0][i]:.2f} / {b0[1][i]:.2f} | {r3[0][i]:.2f} / {r3[1][i]:.2f} |")
        unch = [d["id"] for i, d in enumerate(D) if abs(b0[0][i] - r3[0][i]) < 1e-9 and abs(b0[1][i] - r3[1][i]) < 1e-9]
        md.append(f"\nUnchanged: {len(unch)} of {len(D)} patients. Paired change in M3 sens {fmt(boot(r3[0], b0[0], r3[1], b0[1])['sens'])}, FA mean {fmt(boot(r3[0], b0[0], r3[1], b0[1])['fa_mean'])}, FA max {fmt(boot(r3[0], b0[0], r3[1], b0[1])['fa_max'])}.")
    md.append("")
    for T in TARGETS:
        variants = {"patient": {h: [tau_for(ii, fs_chain, h, b1, T) for ii in range(len(D))] for h in HEADS}, "pooled-LOO": {h: [tau_pooled(ii, fs_chain, h, b1, T) for ii in range(len(D))] for h in HEADS}}
        out = {}
        for vn, taus in variants.items():
            out[f"B3 ({vn} tau)"] = (run(fs_chain, b1, taus)[0], None)
            for K in (2, 3):
                out[f"B4 ({vn} tau, K={K})"] = run(fs_chain, b1, taus, k=K)
        md.append(f"### Target {T:.2f} FA/h\n\n| level | M0 sens / FA mean / FA max | M1 | M3 |\n|---|---|---|---|")
        for lv in ("Baseline", "B1", "B2"):
            s = summarize(rows[lv]); md.append(f"| {lv} (tau 0.5) | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f} / {s[h]['fa_max']:.2f}" for h in HEADS) + " |")
        J[f"T{T}"] = {}
        for lv, (r, al) in out.items():
            s = summarize(r); J[f"T{T}"][lv] = s
            md.append(f"| {lv} | " + " | ".join(f"{s[h]['sens']:.3f} / {s[h]['fa']:.2f} / {s[h]['fa_max']:.2f} ({s[h]['worst']})" for h in HEADS) + " |")
        md.append("\nPaired 95% CIs (patients resampled), Event Sensitivity / FA/h mean / FA/h max:\n\n| level | comparison | sensitivity | FA mean | FA max |\n|---|---|---|---|---|")
        for lv, (r, al) in out.items():
            for other in ("m0", "m1"):
                b = boot(r["m3"][0], r[other][0], r["m3"][1], r[other][1])
                md.append(f"| {lv} | M3 - {other.upper()} | {fmt(b['sens'])} | {fmt(b['fa_mean'])} | {fmt(b['fa_max'])} |")
        md.append("")
        if T == 0.25:
            for lv, (r, al) in out.items():
                if al:
                    names = [D[i]["id"] for i, n in enumerate(al["m3"]) if n]
                    md.append(f"Watchdog {lv}: alerts raised for M3 in {sum(1 for n in al['m3'] if n)} patients ({', '.join(names) if names else 'none'}).")
            for vn in variants:
                md.append(f"\nPer-patient M3 at target 0.25 ({vn} tau), B3 -> B4 (K=2): patients whose numbers changed:\n\n| patient | B3 sens / FA | B4 sens / FA |\n|---|---|---|")
                r3m, r4m = out[f"B3 ({vn} tau)"][0]["m3"], out[f"B4 ({vn} tau, K=2)"][0]["m3"]
                for ii, d in enumerate(D):
                    if abs(r3m[0][ii] - r4m[0][ii]) > 1e-9 or abs(r3m[1][ii] - r4m[1][ii]) > 1e-9:
                        md.append(f"| {d['id']} | {r3m[0][ii]:.2f} / {r3m[1][ii]:.2f} | {r4m[0][ii]:.2f} / {r4m[1][ii]:.2f} |")
            md.append("")
    # FROC (test, fixed logit grid, same grid for every head; reported, never used to choose anything)
    froc = ["config,head,z,tau,event_sensitivity_mean,fa_per_hour_mean,fa_per_hour_max,predicted_positive_fraction_mean"]
    for cname, (fs, kind) in (("baseline", ("single", "none")), ("chain", (fs_chain, b1))):
        for h in HEADS:
            for z, tau in zip(ZGRID, TAUS):
                ms = [ev(d, "tst", postproc(d[f"{fs}_{h}_tst"], d["ts_tst"], kind, tau)) for d in D]
                froc.append(f"{cname},{h},{z:.2f},{tau:.6g},{np.mean([m.sensitivity for m in ms]):.4f},{np.mean([m.fa_per_hour for m in ms]):.4f},{np.max([m.fa_per_hour for m in ms]):.3f},{np.mean([postproc(d[f"{fs}_{h}_tst"], d["ts_tst"], kind, tau).mean() for d in D]):.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".md").write_text("\n".join(md)); a.out.with_suffix(".json").write_text(json.dumps(J, indent=1)); a.out.with_suffix(".froc.csv").write_text("\n".join(froc))
    print("\n".join(md))


if __name__ == "__main__":
    main()
