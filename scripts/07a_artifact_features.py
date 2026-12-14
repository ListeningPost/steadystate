#!/usr/bin/env python3
"""CHB-MIT per-window physiological / artifact scalars (#2a), computed once from the raw EDFs for the windows already in the shards (same files, same order, same 8 s grid as 01_extract_embeddings.py).

Nine channel-aggregated scalars per 8 s window (power from a Hann-tapered FFT; 58-62 Hz mains excluded from every band and from the total; total = 0.5-70 Hz):
  emg_ratio_med, emg_ratio_p90   power(30-70 Hz) / total, median and 90th percentile across channels (muscle: chewing, jaw clench)
  delta_ratio                    power(0.5-4 Hz) / total (median across channels)
  theta_alpha_ratio              power(4-13 Hz) / total
  beta_ratio                     power(13-30 Hz) / total
  log_ll_med, log_ll_max         log of the mean absolute sample-to-sample difference x sampling rate (line length), median and max across channels
  log_rms_med                    log of the RMS amplitude after removing the mean (median across channels; catches flat lines and electrode pops)
  kurt_p90                       90th percentile across channels of the excess kurtosis (brief transients: pops, blinks)
Purely causal and per window: nothing here looks at another window."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis

NAMES = ["emg_ratio_med", "emg_ratio_p90", "delta_ratio", "theta_alpha_ratio", "beta_ratio", "log_ll_med", "log_ll_max", "log_rms_med", "kurt_p90"]
NON_EEG = ("ECG", "VNS", "LOC", "ROC", "PHOTIC", "EKG", "EOG")


def load_extractor():
    spec = importlib.util.spec_from_file_location("ex", Path(__file__).with_name("01_extract_embeddings.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["ex"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def window_features(x: np.ndarray, sfreq: float) -> np.ndarray:
    """x [C, n_win, n_samp] in microvolts -> [n_win, 9]"""
    c, nw, ns = x.shape
    freqs = np.fft.rfftfreq(ns, 1.0 / sfreq)
    mains = (freqs >= 58) & (freqs <= 62)
    def band(lo, hi):
        return (freqs >= lo) & (freqs < hi) & ~mains
    total_m = band(0.5, 70.0)
    xd = x - x.mean(-1, keepdims=True)
    p = np.abs(np.fft.rfft(xd * np.hanning(ns), axis=-1)) ** 2
    total = p[..., total_m].sum(-1) + 1e-12
    r = lambda lo, hi: p[..., band(lo, hi)].sum(-1) / total  # [C, nw]
    emg, delta, ta, beta = r(30, 70), r(0.5, 4), r(4, 13), r(13, 30)
    ll = np.log(np.abs(np.diff(x, axis=-1)).mean(-1) * sfreq + 1e-6)
    rms = np.log(np.sqrt((xd ** 2).mean(-1)) + 1e-6)
    kur = kurtosis(x, axis=-1, fisher=True)
    return np.stack([np.median(emg, 0), np.percentile(emg, 90, axis=0), np.median(delta, 0), np.median(ta, 0), np.median(beta, 0), np.median(ll, 0), ll.max(0), np.median(rms, 0), np.percentile(np.nan_to_num(kur), 90, axis=0)], axis=1).astype(np.float32)


def patient(ex, raw_dir: Path, pid: str, expect: np.ndarray | None) -> np.ndarray:
    import mne
    entries = ex.parse_chb_summary(ex._chb_file(raw_dir, pid, f"{pid}-summary.txt").read_text(errors="replace"))
    feats, sess = [], []
    for idx, e in enumerate(entries):
        raw = mne.io.read_raw_edf(ex._chb_file(raw_dir, pid, e["file"]), preload=False, verbose="ERROR")
        picks = [i for i, n in enumerate(raw.ch_names) if n.strip() not in ("-", "") and not any(k in n.upper() for k in NON_EEG)]
        sf = float(raw.info["sfreq"]); ns = int(round(8.0 * sf)); n_win = len(np.arange(0.0, raw.times[-1] - 8.0 + 1e-6, 8.0))
        if n_win == 0:
            continue
        data = raw.get_data(picks=picks)[:, : n_win * ns] * 1e6
        for a in range(0, n_win, 120):
            b = min(a + 120, n_win)
            feats.append(window_features(data[:, a * ns : b * ns].reshape(len(picks), b - a, ns), sf)); sess.append(np.full(b - a, idx))
        del data
    f = np.concatenate(feats); s = np.concatenate(sess)
    if expect is not None and (len(f) != len(expect) or not np.array_equal(s, expect)):
        raise RuntimeError(f"{pid}: {len(f)} feature windows vs {len(expect)} shard windows (or the per-file split differs)")
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path.home() / "steadystate-data/raw/chbmit")
    ap.add_argument("--shards-dir", type=Path, default=Path.home() / "steadystate-data/combined/universal-brain/chb-mit")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "steadystate-data/artifacts/chb-mit")
    ap.add_argument("--patients", nargs="+", required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ex = load_extractor()
    for pid in a.patients:
        out = a.out_dir / f"{pid}.npz"
        if out.exists():
            continue
        z = np.load(a.shards_dir / f"{pid}.npz", allow_pickle=True)
        f = patient(ex, a.raw_dir, pid, z["session_id"])
        np.savez_compressed(out, feats=f, names=np.array(NAMES), ts=z["timestamp_sec"])
        print(f"[done] {pid} {f.shape}", flush=True)


if __name__ == "__main__":
    main()
