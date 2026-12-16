#!/usr/bin/env python3
"""HN-critique ablation 1, Sleep-EDF half: does a class-balanced naive probe (M1_bal) still collapse when only 5 or 30 minutes of Night 1 are available (N3 / REM not yet seen, so there is nothing to reweight)?

Same pipeline as 02_run_benchmark.py (session protocol: fit on Night 1, test on Night 2; per-dimension z-score from the OTHER subjects; leave-one-subject-out global head; the unchanged primary gate), single last-layer features. Arms:
  m0 global head | m1 published naive probe (unweighted residual on M0) | m1bal balanced standalone probe | m1rbal balanced residual on M0 | m3 anchored patch + fail-closed gate.
The balanced arms use inverse-frequency weights over the classes PRESENT in the fit slice (a class with no examples gets weight 0: it cannot be reweighted into existence) and lambda_l2 = 1e-3, untuned.

PARITY: m0 / m1 / m3 macro-F1 per subject must equal the published per_subject.csv (--reference-csv) to 1e-6, otherwise nothing is reported.

usage: python scripts/24c_balanced_probe_sleep.py --embeddings-dir <encoder>/sleep-edf [--calib-minutes 5] --reference-csv <run>/per_subject.csv --name "CBraMod, 5 min" --report out.md"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
from steadystate.gate import evaluate_metrics
from steadystate.splits import SkipSubject, split_subject


def load_mod(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fn))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True); ap.add_argument("--calib-minutes", type=float, default=None)
    ap.add_argument("--reference-csv", type=Path, nargs="+", required=True, help="candidate published per_subject.csv files; parity with ANY one of them is required"); ap.add_argument("--name", default="encoder"); ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--csv-out", type=Path, default=None)
    a = ap.parse_args()
    bm = load_mod("bm", "02_run_benchmark.py"); bal = load_mod("bal24a", "24a_balanced_probe_scores.py")
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    option_keys = shards[0].option_keys; K = len(option_keys)
    crit = tuple(int(c) for c in manifest.get("critical_classes", [1] if K == 2 else []))
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=crit, min_support_to_gate=3)
    arms = ("m0", "m1", "m1bal", "m1rbal", "m3")
    rows = []
    for i, target in enumerate(shards):
        others = [s for j, s in enumerate(shards) if j != i]
        h_ref = np.concatenate([s.h_last for s in others], axis=0); y_ref = np.concatenate([s.y for s in others], axis=0)
        try:
            sp = split_subject("session", target.timestamp_sec, target.y, target.session_id, crit[0] if crit else None, a.calib_minutes)
        except SkipSubject as why:
            print(f"[skip] {target.subject_id}: {why}", flush=True); continue
        mu, sd = h_ref.mean(0), h_ref.std(0) + 1e-6
        h_ref = (h_ref - mu) / sd
        tgt = (target.h_last - mu) / sd
        glob = fit_global_head(h_ref, y_ref, K); anchor = compute_anchor_stats(h_ref)
        fit_i, sel_i, cer_i, tst_i = sp.fit, sp.select, sp.certify, sp.test
        yf = target.y[fit_i]
        s_fit, s_sel, s_cer, s_tst = (glob.logits(tgt[ix]) for ix in (fit_i, sel_i, cer_i, tst_i))
        p0_cer, p0_tst = glob.predict_proba(tgt[cer_i]), glob.predict_proba(tgt[tst_i])
        probs = {"m0": p0_tst}
        probs["m1"] = fit_naive_probe(s_fit, tgt[fit_i], yf, K).predict_proba(s_tst, tgt[tst_i])
        probs["m1bal"] = bal.fit_balanced_probe(s_fit, tgt[fit_i], yf, K, residual=False).predict_proba(s_tst, tgt[tst_i])
        probs["m1rbal"] = bal.fit_balanced_probe(s_fit, tgt[fit_i], yf, K, residual=True).predict_proba(s_tst, tgt[tst_i])
        m2 = fit_anchored_patch(s_fit, tgt[fit_i], yf, K, anchor=anchor, s_base_val=s_sel, h_val=tgt[sel_i], y_val=target.y[sel_i], critical_classes=crit)
        cert = certify_patch(p0_cer, m2.predict_proba(s_cer, tgt[cer_i]), target.y[cer_i], K, option_keys, policy)
        probs["m3"] = m2.predict_proba(s_tst, tgt[tst_i]) if cert.passed else p0_tst
        row = {"subject_id": target.subject_id, "gate_passed": int(cert.passed), "fit_classes": int(len(np.unique(yf))), "fit_windows": int(len(fit_i))}
        for arm in arms:
            m = evaluate_metrics(probs[arm], target.y[tst_i], K)
            row[f"{arm}_macro_f1"] = m.macro_f1
            for c, k in enumerate(option_keys):
                row[f"{arm}_rec_{k}"] = float("nan") if m.per_class_recall[c] is None else float(m.per_class_recall[c])
        rows.append(row)
        print(f"[done] {target.subject_id} gate={row['gate_passed']} fit_classes={row['fit_classes']}", flush=True)
    if a.csv_out:
        with a.csv_out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ---- parity with the published run (any candidate)
    last_bad, ok_ref = [], None
    for cand in a.reference_csv:
        if not cand.exists():
            continue
        ref = {r["subject_id"]: r for r in csv.DictReader(cand.open())}
        bad = [f"{r['subject_id']} {arm}: {r[f'{arm}_macro_f1']:.6f} vs {ref[r['subject_id']][f'{arm}_macro_f1']}" for r in rows for arm in ("m0", "m1", "m3")
               if r["subject_id"] not in ref or abs(r[f"{arm}_macro_f1"] - float(ref[r["subject_id"]][f"{arm}_macro_f1"])) > 1e-6]
        if not bad and len(rows) == len(ref):
            ok_ref = cand; break
        last_bad = [f"{cand}: {len(rows)} subjects vs {len(ref)}"] + bad[:8]
    if ok_ref is None:
        print("PARITY FAILED\n" + "\n".join(last_bad)); sys.exit(2)
    print(f"parity OK on {len(rows)} subjects against {ok_ref}")
    col = lambda arm, k="macro_f1": np.array([r[f"{arm}_{k}"] for r in rows], float)  # noqa: E731
    ci = lambda d: bm.paired_bootstrap_ci(d)  # noqa: E731
    fmt = lambda s: f"{100 * s['mean']:+.2f} [{100 * s['ci_low']:+.2f}, {100 * s['ci_high']:+.2f}]"  # noqa: E731
    md = [f"## {a.name}: balanced-probe ablation on Sleep-EDF ({len(rows)} subjects, Night 1 -> Night 2, parity with the published run verified)", "",
          f"Fit-slice classes: {int(np.median([r['fit_classes'] for r in rows]))} of {K} present for the median subject (minimum {min(r['fit_classes'] for r in rows)}). M3 gate passed on {sum(r['gate_passed'] for r in rows)}/{len(rows)}.", "",
          "| arm | macro-F1 | change vs M0 (pts, paired 95% CI) |", "|---|---:|---|"]
    names = {"m0": "M0 population head", "m1": "M1 naive probe (published)", "m1bal": "M1_bal balanced standalone", "m1rbal": "M1r_bal balanced residual on M0", "m3": "M3 certified patch"}
    for arm in arms:
        md.append(f"| {names[arm]} | {np.nanmean(col(arm)):.3f} | " + ("-" if arm == "m0" else fmt(ci(col(arm) - col("m0")))) + " |")
    md += ["", "| A - B | macro-F1 (pts, paired 95% CI) |", "|---|---|"]
    for A, B in (("m3", "m1bal"), ("m3", "m1rbal"), ("m1bal", "m1"), ("m1rbal", "m1"), ("m3", "m1")):
        md.append(f"| {A.upper()} - {B.upper()} | {fmt(ci(col(A) - col(B)))} |")
    md += ["", "Per-stage recall (mean over subjects; stages absent from a subject's Night 2 are skipped):", "", "| arm | " + " | ".join(option_keys) + " |", "|---|" + "---:|" * K]
    for arm in arms:
        md.append(f"| {names[arm]} | " + " | ".join(f"{np.nanmean(col(arm, f'rec_{k}')):.3f}" for k in option_keys) + " |")
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
