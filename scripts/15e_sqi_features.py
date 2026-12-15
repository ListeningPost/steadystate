#!/usr/bin/env python3
"""Part 4 (exploratory), step 1: signal-quality metrics for EVERY select and test window of the 06a scores (both encoders share the file).
Prompted by the Part 1 autopsy (not pre-registered in the plan). Same per-window metrics as 15a (raw unfiltered 8 s, scalp bipolar channels);
one npz per patient with ts and the metric arrays, keyed by the union of timestamps in the cb and ub score dirs. No model, CPU only.

usage: python scripts/15e_sqi_features.py --scores-dirs R/cb_scores_s1 R/ub_scores_s1 --raw-dir raw/chbmit --out-dir R/sqi --jobs 5
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def work(args):
    pid, dirs, raw_dir, out_dir = args
    import mne
    out = Path(out_dir) / f"{pid}.npz"
    if out.exists():
        return pid, -1
    ex = _load("ex", "01_extract_embeddings.py"); au = _load("au", "15a_fa_autopsy.py")
    ts = set()
    for d in dirs:
        f = Path(d) / f"{pid}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True); ts |= set(np.round(z["ts_sel"], 3).tolist()) | set(np.round(z["ts_tst"], 3).tolist())
    ts = np.array(sorted(ts)); win = 8.0
    raw_dir = Path(raw_dir)
    entries = ex.parse_chb_summary(ex._chb_file(raw_dir, pid, f"{pid}-summary.txt").read_text(errors="replace"))
    paths = {e["file"]: ex._chb_file(raw_dir, pid, e["file"]) for e in entries}
    durations = {f: float(mne.io.read_raw_edf(p, preload=False, verbose="ERROR").times[-1]) for f, p in paths.items()}
    t0 = ex.chb_timeline(entries, durations)
    order = sorted(entries, key=lambda e: t0[e["file"]]); starts_abs = np.array([t0[e["file"]] for e in order])
    kidx = np.searchsorted(starts_abs, ts + 1e-6, side="right") - 1
    keys = ["dom_ratio", "top1_share", "top2_share", "flat", "rail500", "rail1000", "emg", "line", "transient"]
    M = {k: np.full(len(ts), np.nan) for k in keys}
    for k in np.unique(kidx):
        fname = order[int(k)]["file"]; sel = np.where(kidx == k)[0]
        raw = mne.io.read_raw_edf(paths[fname], preload=False, verbose="ERROR"); fs = float(raw.info["sfreq"])
        keep, seen = [], set()
        for ch in raw.ch_names:
            b = ex._bipolar(ch)
            if b is not None and b not in seen:
                seen.add(b); keep.append(ch)
        if not keep:
            keep = [ch for ch in raw.ch_names if ch.upper() not in ("ECG", "VNS") and not ch.startswith("-") and not ch.upper().startswith("ECG")]
        X = raw.get_data(picks=keep) * 1e6
        for i in sel:
            s = int(round((ts[i] - t0[fname]) * fs)); x = X[:, s:s + int(win * fs)]
            if x.shape[1] < int(win * fs) - 1:
                continue
            m = au.window_metrics(x, fs)
            for kk in keys:
                M[kk][i] = m[kk]
    np.savez(out, ts=ts, **M)
    return pid, len(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dirs", nargs="+", required=True); ap.add_argument("--raw-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--jobs", type=int, default=5); ap.add_argument("--patients", nargs="*", default=None)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    pids = sorted({p.stem for d in a.scores_dirs for p in Path(d).glob("chb*.npz")})
    if a.patients:
        pids = [p for p in pids if p in a.patients]
    import time
    t = time.time()
    with Pool(a.jobs) as pool:
        for pid, n in pool.imap_unordered(work, [(p, a.scores_dirs, a.raw_dir, a.out_dir) for p in pids]):
            print(f"[{pid}] {n} windows  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
