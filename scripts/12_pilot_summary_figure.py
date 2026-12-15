#!/usr/bin/env python3
"""Render figures/pilot_summary.png: Panel A (seizure sensitivity, three encoders), B (conformal review burden), C (drift-storm control).

Panel A numbers are the M0/M1/M3 event sensitivities of the pilot runs (results tables from 05_results_markdown.py for universal-brain-base and LaBraM; CBraMod from the same
02_run_benchmark.py run, 17 patients because chb12 has no electrode present in every file). Panels B and C are the universal-brain-base results, unchanged."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRAY, RED, TEAL, ORANGE, INK = "#64748b", "#dc2626", "#0f766e", "#d97706", "#111827"
ENCODERS = [  # label, (M0, M1, M3) event sensitivity in %
    ("universal-brain-base\n(Meta, 85M)", (59.3, 36.3, 81.7)),
    ("LaBraM\n(Open EEG)", (19.3, 25.6, 61.1)),
    ("CBraMod\n(BSD-3, 4.9M; 17 patients)", (26.9, 35.3, 72.1)),
]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=Path("figures/pilot_summary.png")); a = ap.parse_args()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (A, B, C) = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=150, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig.suptitle("SteadyState Pilot Summary — CHB-MIT Epilepsy (18 patients, 125 seizures, 421.6 h; CBraMod 17 patients, 89 seizures; strict LOSO chronological splits)", fontsize=13, fontweight="bold", y=0.99)

    w = 0.26
    for j, (col, name) in enumerate(((GRAY, "M0 Global head"), (RED, "M1 Naive probe"), (TEAL, "M3 Certified patch"))):
        xs = [i + (j - 1) * w for i in range(len(ENCODERS))]
        vals = [v[j] for _, v in ENCODERS]
        A.bar(xs, vals, w, color=col, label=name)
        for x, v in zip(xs, vals):
            A.text(x, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    A.set_xticks(range(len(ENCODERS)), [n for n, _ in ENCODERS], fontsize=9); A.set_ylim(0, 100); A.set_ylabel("Event sensitivity (%)", fontweight="bold")
    A.set_title("A. Seizure Sensitivity (CHB-MIT)", fontweight="bold"); A.legend(loc="upper right", frameon=False, fontsize=9); A.grid(axis="y", alpha=0.25, linestyle="--")

    for ax, items, ylab, title, ymax in (
        (B, [("Cold\nMondrian\n(M3)", 64.6, ORANGE, "64.6%\n(100% cov)"), ("Unpatched\nM0 Warm\n(a_sz=0.15)", 34.9, GRAY, "34.9%\n(97.3% cov)"), ("Certified\nM3 Warm\n(a_sz=0.15)", 15.5, TEAL, "15.5%\n(99.7% cov)")], "Clinician abstention rate (%)", "B. Conformal Review Burden (universal-brain)", 82),
        (C, [("M1 Naive\nProbe", 29.17, RED, "29.17 FA/h\n(36.3% sens)"), ("M3 Patch\n(no guard)", 8.31, ORANGE, "8.31 FA/h\n(81.7% sens)"), ("M3 + Watchdog\n(K=2 fallback)", 2.30, TEAL, "2.30 FA/h\n(75.1% sens)")], "Worst-patient FA/h (60s re-paged)", "C. Post-Certification Drift Storm Control (universal-brain)", 35),
    ):
        for i, (_, v, col, lab) in enumerate(items):
            ax.bar(i, v, 0.55, color=col); ax.text(i, v + ymax * 0.015, lab, ha="center", fontweight="bold", fontsize=9)
        ax.set_xticks(range(3), [t[0] for t in items], fontsize=9); ax.set_ylim(0, ymax); ax.set_ylabel(ylab, fontweight="bold"); ax.set_title(title, fontweight="bold", fontsize=11); ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); a.out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out); print("wrote", a.out)


if __name__ == "__main__":
    main()
