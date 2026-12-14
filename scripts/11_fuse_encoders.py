#!/usr/bin/env python3
"""Concatenate two frozen encoders' cached embeddings, window for window, into a new cohort folder (no new extraction).

`02_run_benchmark.py` already z-scores every coordinate with the OTHER subjects' mean and standard deviation (leave-one-subject-out), so each encoder's block reaches the solver with unit variance per coordinate, computed on reference subjects
only: that is the unit-RMS-per-coordinate rescaling, with no leakage and no extra step. Concatenating the raw embeddings is therefore enough, and the unchanged M0 -> M2 -> M3 ladder and B4 watchdog run on the fused cohort. Windows must match exactly
(labels, timestamps, sessions) between the two encoders or the subject is refused."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True); ap.add_argument("--b", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    ma, mb = (json.loads((p / "cohort_manifest.json").read_text()) for p in (a.a, a.b))
    for k in ("dataset", "option_keys", "critical_classes", "window_sec"):
        if ma[k] != mb[k]:
            raise SystemExit(f"manifests disagree on {k}")
    n_ok = 0
    for fa in sorted(a.a.glob("*.npz")):
        fb = a.b / fa.name
        if not fb.exists():
            print(f"[skip] {fa.stem}: not in {a.b}"); continue
        A, B = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
        if len(A["y"]) != len(B["y"]) or not (np.array_equal(A["y"], B["y"]) and np.array_equal(A["session_id"], B["session_id"]) and np.allclose(A["timestamp_sec"], B["timestamp_sec"])):
            print(f"[refuse] {fa.stem}: windows differ between the encoders ({len(A['y'])} vs {len(B['y'])})"); continue
        sha = hashlib.sha256((str(A["encoder_sha256"]) + str(B["encoder_sha256"])).encode()).hexdigest()
        np.savez_compressed(a.out / fa.name, h_last=np.concatenate([A["h_last"], B["h_last"]], axis=1), h_layers=np.concatenate([A["h_layers"], B["h_layers"]], axis=2), y=A["y"], session_id=A["session_id"], timestamp_sec=A["timestamp_sec"],
                            subject_id=A["subject_id"], option_keys=A["option_keys"], encoder_id=f"{A['encoder_id']}+{B['encoder_id']}", encoder_sha256=sha)
        n_ok += 1
    man = dict(ma); man["encoder"] = f"{ma['encoder']}+{mb['encoder']}"; man["encoder_id"] = f"{ma['encoder_id']}+{mb['encoder_id']}"; man["encoder_sha256"] = "fused"
    (a.out / "cohort_manifest.json").write_text(json.dumps(man, indent=2)); print(f"fused {n_ok} subjects -> {a.out}")


if __name__ == "__main__":
    main()
