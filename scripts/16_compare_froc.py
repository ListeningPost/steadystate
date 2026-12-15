#!/usr/bin/env python3
"""Paired comparison of two 06a score directories on the locked valid-FROC (M3, single-window features, 60 s re-paged alarms, predicted-positive fraction <= 5%): sensitivity at mean FA/h <= 0.25 / 0.35 / 0.50,
the difference (arm - baseline) with a paired subject bootstrap 95% CI (10,000 resamples, common patients). Reuses the curve code of 13_dense_persistence.py unchanged (rule 1-of-1 = no persistence).

usage: python scripts/16_compare_froc.py --arm <scores dir> --baseline <scores dir> --name "CBraMod + Stage 4a" --report out.md"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def load_13():
    spec = importlib.util.spec_from_file_location("p13", Path(__file__).with_name("13_dense_persistence.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["p13"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=Path, required=True); ap.add_argument("--baseline", type=Path, required=True); ap.add_argument("--name", default="arm"); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(); p = load_13()
    A, B = p.load(a.arm), p.load(a.baseline)
    ids = sorted({d["id"] for d in A} & {d["id"] for d in B}); A = [d for d in A if d["id"] in ids]; B = [d for d in B if d["id"] in ids]
    ca, cb = p.curves(A, 1, 1), p.curves(B, 1, 1)
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]
    allp = np.arange(len(ids))
    md = [f"## {a.name} vs baseline ({len(ids)} common patients: {', '.join(ids)})", "", "| budget (mean FA/h) | baseline | " + a.name + " | difference (paired 95% CI) |", "|---|---|---|---|"]
    out = {}
    for b in (0.25, 0.35, 0.50):
        sa, sb = p.stat(ca, allp, b), p.stat(cb, allp, b)
        d = np.array([p.stat(ca, i, b) - p.stat(cb, i, b) for i in boot]); d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [2.5, 97.5]); out[b] = (sa, sb, sa - sb, lo, hi)
        md.append(f"| <= {b:.2f} | {sb:.3f} | {sa:.3f} | {sa - sb:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    sa, sb, dd, lo, hi = out[0.25]
    md += ["", f"Bar (plan FA4): paired 95% CI above 0 over the baseline at <= 0.25 FA/h (baseline {sb:.3f}): arm {sa:.3f}, difference {dd:+.3f} [{lo:+.3f}, {hi:+.3f}] -> **{'PASS' if lo > 0 else 'no'}**"]
    a.report.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
