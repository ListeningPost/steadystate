#!/usr/bin/env python3
"""Pack three CHB-MIT test streams into the demo Space's trace file.

Only derived per-window seizure probabilities (float16), the window label and a relative timestamp are kept. No EEG samples, no channel data, no recording names, no clock time (timestamps are shifted to start at 0).
Patients are shown only by their public CHB-MIT case code. One block of keys per encoder, prefixed with its short name.
Usage: python scripts/09_build_space_trace.py --probs universal-brain=<dir with chb*.npz> cbramod=<dir> --out dist/hf/steadystate-demo-space/trace.npz"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CASES = ("chb14", "chb04", "chb06")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True, help="encoder=dir of per-patient probability dumps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out: dict[str, np.ndarray] = {}
    for spec in a.probs:
        enc, _, folder = spec.partition("=")
        for sid in CASES:
            d = np.load(Path(folder) / f"{sid}.npz", allow_pickle=True)
            ts = d["ts_tst"].astype(np.float64)
            k = f"{enc}_{sid}"
            out[f"{k}_ts"] = (ts - ts.min()).astype(np.float32)
            out[f"{k}_y"] = d["y_tst"].astype(np.uint8)
            out[f"{k}_p0"] = d["p0_tst"][:, 1].astype(np.float16)
            out[f"{k}_p3"] = d["p3_tst"][:, 1].astype(np.float16)
            out[f"{k}_y_cert"] = d["y_cer"].astype(np.uint8)
            out[f"{k}_p3_cert"] = d["p3_cer"][:, 1].astype(np.float16)
            out[f"{k}_gate"] = np.array(int(d["gate_passed"]), dtype=np.uint8)
            out[f"{k}_window_sec"] = np.array(float(d["window_sec"]), dtype=np.float32)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
