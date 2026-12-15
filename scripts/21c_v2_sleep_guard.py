#!/usr/bin/env python3
"""Sleep-EDF non-regression guard (plan section 2.3 item 3): M3 macro-F1 of 02_run_benchmark.py at its default calibration (first 70% of night 1), 75 subjects, v2 minus pretrained, paired subject bootstrap (10,000, 95% CI).
Guard passes when the mean drop is <= 0.010 (diff >= -0.010) AND the CI lower bound of the difference is >= -0.020. FA4a is reported descriptively when its run exists.
usage: python scripts/21c_v2_sleep_guard.py --runs pre=<dir> v2=<dir> [a4=<dir>] --parity-dir <old pretrained run dir> --out out.md"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--parity-dir", type=Path, default=None); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    R = {kv.split("=")[0]: pd.read_csv(Path(kv.split("=")[1]) / "per_subject.csv").set_index("subject_id").sort_index() for kv in a.runs}
    ids = R["pre"].index; assert all((r.index == ids).all() for r in R.values()); n = len(ids); rng = np.random.default_rng(0); boots = [rng.integers(0, n, n) for _ in range(10000)]
    md = [f"## Sleep-EDF non-regression guard (n = {n} subjects, default calibration)", ""]
    if a.parity_dir is not None:
        old = pd.read_csv(a.parity_dir / "per_subject.csv").set_index("subject_id").sort_index()
        md += [f"Parity with the earlier pretrained run: max |m3_macro_f1 difference| = {float(np.abs(old['m3_macro_f1'] - R['pre']['m3_macro_f1']).max()):.2e}, max |m0| = {float(np.abs(old['m0_macro_f1'] - R['pre']['m0_macro_f1']).max()):.2e}, gate pass identical: {bool((old['gate_passed'] == R['pre']['gate_passed']).all())}.", ""]
    md += ["| arm | gate pass rate | M0 macro-F1 | M3 macro-F1 | M3 - M0 [95% CI] |", "|---|---|---|---|---|"]
    out = {}
    for k, r in R.items():
        d = (r["m3_macro_f1"] - r["m0_macro_f1"]).values; ci = np.percentile([d[b].mean() for b in boots], [2.5, 97.5])
        md.append(f"| {k} | {r['gate_passed'].mean():.3f} | {r['m0_macro_f1'].mean():.4f} | {r['m3_macro_f1'].mean():.4f} | {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    md += ["", "| comparison (first - second) | M3 macro-F1 difference [95% CI] | M0 macro-F1 difference [95% CI] |", "|---|---|---|"]
    for k in R:
        if k == "pre":
            continue
        row = []
        for col in ("m3_macro_f1", "m0_macro_f1"):
            d = (R[k][col] - R["pre"][col]).values; ci = np.percentile([d[b].mean() for b in boots], [2.5, 97.5]); row.append(f"{d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
            if k == "v2" and col == "m3_macro_f1":
                out = {"diff": float(d.mean()), "lo": float(ci[0]), "hi": float(ci[1])}
        md.append(f"| {k} - pre | " + " | ".join(row) + " |")
    ok = out["diff"] >= -0.010 and out["lo"] >= -0.020
    md += ["", f"Guard (drop <= 0.010 and paired CI lower bound >= -0.020): v2 - pretrained M3 macro-F1 = {out['diff']:+.4f} [{out['lo']:+.4f}, {out['hi']:+.4f}] -> **{'PASS' if ok else 'FAIL'}**"]
    out["pass"] = bool(ok); a.out.write_text("\n".join(md) + "\n"); a.out.with_suffix(".json").write_text(json.dumps(out)); print("\n".join(md))


if __name__ == "__main__":
    main()
