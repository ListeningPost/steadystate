#!/usr/bin/env python3
"""Day 3 plotting script: Render the 3 Hero Charts directly from benchmark outputs.

Outputs:
  - fig1_silent_collapse_quadrant.png
  - fig2_conformal_drift_sla.png
  - fig3_bedside_footprint.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_rows(csv_path: Path) -> list[dict[str, float]]:
    with csv_path.open() as f:
        def num(v: str):
            try:
                return float(v)
            except ValueError:
                return v  # a text column (subject id, the gate's rejection reasons)

        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]  # type: ignore


def plot_fig1_silent_collapse(rows: list[dict[str, float]], summary: dict, out_path: Path) -> None:
    d_acc_m1 = np.array([(r["m1_acc"] - r["m0_acc"]) * 100.0 for r in rows])
    d_rec_m1 = np.array([(r["m1_crit_recall"] - r["m0_crit_recall"]) * 100.0 for r in rows])
    d_acc_m3 = np.array([(r["m3_acc"] - r["m0_acc"]) * 100.0 for r in rows])
    d_rec_m3 = np.array([(r["m3_crit_recall"] - r["m0_crit_recall"]) * 100.0 for r in rows])

    fig, ax = plt.subplots(figsize=(8.5, 6.0), dpi=200)
    ax.axhline(0, color="#666666", lw=1.0, ls="--")
    ax.axvline(0, color="#666666", lw=1.0, ls="--")

    # Shade the "Silent Collapse" danger quadrant (+accuracy, -rare-class recall)
    x_max = max(float(np.nanmax(np.concatenate([d_acc_m1, d_acc_m3, [5.0]]))) + 2.0, 6.0)
    x_min = min(float(np.nanmin(np.concatenate([d_acc_m1, d_acc_m3, [-5.0]]))) - 2.0, -6.0)
    y_max = max(float(np.nanmax(np.concatenate([d_rec_m1, d_rec_m3, [10.0]]))) + 4.0, 15.0)
    y_min = min(float(np.nanmin(np.concatenate([d_rec_m1, d_rec_m3, [-10.0]]))) - 4.0, -25.0)

    ax.fill_between([0, x_max], y_min, 0, color="#ef4444", alpha=0.10, label="Silent Collapse Zone (+Acc, −Rare Recall)")
    ax.fill_between([0, x_max], 0, y_max, color="#10b981", alpha=0.08, label="Certified Safe Gain Zone")

    ax.scatter(d_acc_m1, d_rec_m1, s=55, c="#dc2626", alpha=0.80, edgecolors="white", lw=0.6, label="M1: Naive Per-Patient Probe")
    ax.scatter(d_acc_m3, d_rec_m3, s=65, c="#059669", marker="D", alpha=0.90, edgecolors="white", lw=0.6, label="M3: LP Certified CPU Head Patch")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Overall Accuracy Change vs. Global Base (percentage points)")
    ax.set_ylabel(f"Critical Class ({summary.get('critical_class', 'rare')}) Recall Change (percentage points)")
    ax.set_title(f"Accuracy change against rare-class recall change, per subject ({summary.get('dataset', '')}, {summary.get('encoder', '')})")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig2_conformal_drift(drift_npz: Path, out_path: Path) -> None:
    d = np.load(drift_npz)
    t_hours = d["timestamp_sec"] / 3600.0
    alpha_pct = float(d["alpha_target"]) * 100.0
    aci_err = d["conformal_rolling_err"] * 100.0
    static_err = d["static_conformal_rolling_err"] * 100.0 if "static_conformal_rolling_err" in d else None
    top1 = d["top1_rolling_err"] * 100.0 if "top1_rolling_err" in d else d["raw_rolling_err"] * 100.0
    abstained = d["abstained"].astype(bool)

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    # the two conformal curves are the SAME metric (the share of windows whose true label is outside the prediction set): the SLA is about these. Top-1 error is a different quantity and is drawn thin, for scale only.
    ax.plot(t_hours, top1, color="#94a3b8", lw=1.0, alpha=0.9, label="Top-1 error of the global head (different metric, for scale)")
    if static_err is not None:
        ax.plot(t_hours, static_err, color="#dc2626", lw=1.8, alpha=0.9, label="Static split conformal: set miscoverage (calibrated once)")
    ax.plot(t_hours, aci_err, color="#0284c7", lw=2.0, label="Online ACI: set miscoverage")
    ax.axhline(alpha_pct, color="#0f172a", lw=1.3, ls="--", label=f"Target miscoverage (alpha = {alpha_pct:.1f}%)")
    y_top = max(float(np.max(top1)), alpha_pct * 2.5, 12.0) * 1.08
    if np.any(abstained):
        ax.scatter(t_hours[abstained], np.full(int(np.sum(abstained)), y_top * 0.96), s=8, c="#f59e0b", alpha=0.5, label="Online ACI abstains (set larger than one)")
    ax.set_ylim(0, y_top)
    ax.set_xlabel("Elapsed time in the test stream (hours)")
    ax.set_ylabel("Rolling rate (%), window of 100")
    ax.set_title(f"Miscoverage under drift: static vs online conformal (subject {str(d['subject_id'])})")
    ax.legend(loc="upper left", frameon=True, fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig3_footprint(summary: dict, csv_path: Path, out_path: Path) -> None:
    """Measured values only: the per-subject CPU fit time and the certified patch size from this run. The one reference line is a LoRA adapter we actually measured on the platform (Qwen3-8B, rank 16: 174,655,536 bytes), labelled as such;
    no fine-tuning time is drawn, because none was measured for these encoders."""
    import csv

    rows = list(csv.DictReader(csv_path.open())) if csv_path.exists() else []
    fit = np.array([float(r["fit_ms"]) for r in rows]) if rows else np.array([float(summary.get("median_fit_ms", 0.0))])
    patch_kb = float(summary.get("median_patch_kb", 0.0))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.2), dpi=200)
    ax1.hist(fit, bins=20, color="#059669")
    ax1.axvline(float(np.median(fit)), color="#0f172a", ls="--", lw=1.2, label=f"median {np.median(fit):.0f} ms")
    ax1.set_xlabel("Per-subject patch fit time on CPU (ms)")
    ax1.set_ylabel("Subjects")
    ax1.set_title("CPU calibration time (measured)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.2)
    ax2.bar(["Certified patch\n(this run, median)", "Reference: LoRA adapter\n(Qwen3-8B, rank 16,\nmeasured on LP)"], [patch_kb, 174_655_536 / 1024.0], color=["#0284c7", "#94a3b8"])
    ax2.set_yscale("log")
    ax2.set_ylabel("Artifact size (KB, log scale)")
    ax2.set_title("Artifact size (measured)")
    ax2.text(0, patch_kb * 1.3, f"{patch_kb:.1f} KB", ha="center", va="bottom", fontweight="bold", color="#0284c7")
    ax2.grid(axis="y", alpha=0.2)
    fig.suptitle("Footprint of the certified patch", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Hero Charts 1-3 from benchmark outputs.")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = _load_rows(args.results_dir / "per_subject.csv")
    summary = json.loads((args.results_dir / "summary.json").read_text())

    plot_fig1_silent_collapse(rows, summary, args.results_dir / "fig1_silent_collapse_quadrant.png")
    drift_path = args.results_dir / "drift_trace.npz"
    if drift_path.exists():
        plot_fig2_conformal_drift(drift_path, args.results_dir / "fig2_conformal_drift_sla.png")
    plot_fig3_footprint(summary, args.results_dir / "per_subject.csv", args.results_dir / "fig3_bedside_footprint.png")
    print(f"Rendered figures in {args.results_dir}")


if __name__ == "__main__":
    main()
