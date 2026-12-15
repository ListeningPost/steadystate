#!/usr/bin/env python3
"""Part 1 of PLAN-steadystate-zero-train-fa-defense.md: a physical autopsy of the false-alarm windows. No model, no training.

For one encoder's 06a scores (single-window features, certified M3, tau 0.5 on the TEST slice) it pulls the raw, unfiltered CHB-MIT 8 s waveforms for
  FA  : predicted seizure, label non-seizure   (all of them)
  TP  : predicted seizure, label seizure       (all)
  FN  : predicted non-seizure, label seizure   (all)
  BG  : predicted non-seizure, label non-seizure (a fixed-seed random sample of --n-background)
and measures six physical quantities per window, on the channels CBraMod would see (scalp bipolar pairs present in the patient's files, repeated pairs once):
  1. border   : seconds from the window to the nearest annotated seizure onset or offset in the same file (0 = overlaps one); bucket: within 120 s
  2. dominance: variance of the loudest channel over the median channel variance (ratio), and the share of the window's total variance in the top-1 and top-2 channels
  3. flat/rail: any channel with std < 1e-3 uV (flat); any sample with |x| > 500 uV (rail500, the plan's cut-off); and, because ordinary CHB-MIT background reaches 450-550 uV on single channels, any sample with |x| > 1000 uV (rail1000)
  4. emg      : power in 25-45 Hz over power in 1-25 Hz (Welch, mean over channels)
  5. line     : power in 58-62 Hz over power in 0.5 Hz-Nyquist
  6. transient: max over median of the eight 1 s RMS values (all channels pooled)
The cut-offs for the buckets are fixed BEFORE looking at false alarms: dominance ratio > 10 or top-1 share > 0.5 (a single-lead pop / bad lead), transient > 3 (an isolated second), and for emg and line the 90th percentile of the background windows. A bucket percentage for false alarms means little without the same
percentage for background, so both are reported, with the excess.

The Part 3 trigger of the plan is evaluated here as well: the share of false alarms with an outlier channel (dominance bucket or flat/rail) or an outlier second (transient bucket); the plan runs Part 3 when either is >= 25%.

Timestamps in the 06a scores are the extractor's: start within the file + the file's absolute start from `chb_timeline`; the file is the last one starting at or before the timestamp.

usage: python scripts/15a_fa_autopsy.py --scores-dir ~/steadystate-data/results/eng/cb_scores_s1 --raw-dir ~/steadystate-data/raw/chbmit --name CBraMod --out results/eng/autopsy_cb.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SZ_NEAR_SEC = 120.0
DOM_RATIO, DOM_SHARE, TRANSIENT = 10.0, 0.5, 3.0
TOP_PATIENTS = ("chb06", "chb04", "chb08", "chb09")


def load_extractor():
    spec = importlib.util.spec_from_file_location("ex", Path(__file__).with_name("01_extract_embeddings.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["ex"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def window_metrics(x: np.ndarray, fs: float) -> dict[str, float]:
    """x [C, T] in microvolts, unfiltered."""
    from scipy.signal import welch

    flat = bool((x.std(axis=1) < 1e-3).any()); mx = float(np.abs(x).max())
    xc = x - x.mean(axis=1, keepdims=True)
    var = xc.var(axis=1) + 1e-12
    srt = np.sort(var)[::-1]
    f, p = welch(xc, fs=fs, nperseg=int(2 * fs), axis=1); p = p.mean(axis=0)
    band = lambda lo, hi: float(p[(f >= lo) & (f < hi)].sum())
    k = int(fs); n = xc.shape[1] // k
    rms = np.array([np.sqrt((xc[:, i * k:(i + 1) * k] ** 2).mean()) for i in range(n)])
    return {
        "dom_ratio": float(srt[0] / np.median(var)), "top1_share": float(srt[0] / var.sum()), "top2_share": float(srt[:2].sum() / var.sum()),
        "flat": float(flat), "rail500": float(mx > 500.0), "rail1000": float(mx > 1000.0), "emg": band(25, 45) / max(band(1, 25), 1e-12), "line": band(58, 62) / max(band(0.5, fs / 2), 1e-12),
        "transient": float(rms.max() / max(np.median(rms), 1e-9)),
    }


def border_distance(start: float, win: float, seizures: list[tuple[int, int]]) -> float:
    if not seizures:
        return float("inf")
    end = start + win; d = []
    for a, b in seizures:
        if start < b and end > a:
            return 0.0
        d += [abs(start - b), abs(end - a), abs(start - a), abs(end - b)]
    return float(min(d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-background", type=int, default=500)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--max-per-group", type=int, default=0, help="cap each of FA / TP / FN per patient (0 = all), only for a quick test")
    a = ap.parse_args()
    import mne

    ex = load_extractor(); rng = np.random.default_rng(0); win = 8.0
    files = sorted(p for p in a.scores_dir.glob("chb*.npz") if not a.patients or p.stem in a.patients)
    # 1) per patient: select the windows
    sel: dict[str, dict] = {}
    bg_pool = []
    for fp in files:
        d = np.load(fp, allow_pickle=True); pid = fp.stem
        ts, y, p = d["ts_tst"], d["y_tst"], d["single_m3_tst"]; pred = (p > a.tau).astype(int)
        grp = {"FA": np.where((pred == 1) & (y == 0))[0], "TP": np.where((pred == 1) & (y == 1))[0], "FN": np.where((pred == 0) & (y == 1))[0]}
        if a.max_per_group:
            grp = {k: v[: a.max_per_group] for k, v in grp.items()}
        sel[pid] = {"ts": ts, "grp": grp}
        bg_pool += [(pid, int(i)) for i in np.where((pred == 0) & (y == 0))[0]]
    pick = rng.choice(len(bg_pool), size=min(a.n_background, len(bg_pool)), replace=False)
    for j in sorted(pick):
        pid, i = bg_pool[j]; sel[pid]["grp"].setdefault("BG", []); sel[pid]["grp"]["BG"] = np.append(sel[pid]["grp"]["BG"], i).astype(int)
    # 2) per patient: map each window to (file, start) and measure it
    rows = []; fallback: set[str] = set()
    for pid, s in sel.items():
        summary = ex._chb_file(a.raw_dir, pid, f"{pid}-summary.txt")
        entries = ex.parse_chb_summary(summary.read_text(errors="replace"))
        paths = {e["file"]: ex._chb_file(a.raw_dir, pid, e["file"]) for e in entries}
        durations = {f: float(mne.io.read_raw_edf(p, preload=False, verbose="ERROR").times[-1]) for f, p in paths.items()}
        t0 = ex.chb_timeline(entries, durations)
        order = sorted(entries, key=lambda e: t0[e["file"]]); starts_abs = np.array([t0[e["file"]] for e in order])
        want: dict[str, list[tuple[str, int, float]]] = {}
        for g, idx in s["grp"].items():
            for i in idx:
                t = float(s["ts"][i]); k = int(np.searchsorted(starts_abs, t + 1e-6, side="right") - 1); e = order[k]
                want.setdefault(e["file"], []).append((g, int(i), t - t0[e["file"]]))
        for fname, items in want.items():
            raw = mne.io.read_raw_edf(paths[fname], preload=False, verbose="ERROR"); fs = float(raw.info["sfreq"])
            keep, seen = [], set()
            for ch in raw.ch_names:
                b = ex._bipolar(ch)
                if b is not None and b not in seen:
                    seen.add(b); keep.append(ch)
            if not keep:  # a file whose channel names are not scalp pairs (chb12 stores some montages differently): every recorded EEG channel except ECG, VNS and empty ones
                keep = [ch for ch in raw.ch_names if ch.upper() not in ("ECG", "VNS") and not ch.startswith("-") and not ch.upper().startswith("ECG")]
                fallback.add(pid)
            seiz = next(e["seizures"] for e in entries if e["file"] == fname)
            for g, i, st in items:
                x = raw.get_data(picks=keep, start=int(round(st * fs)), stop=int(round((st + win) * fs))) * 1e6
                if x.shape[1] < int(win * fs) - 1:
                    continue
                m = window_metrics(x, fs); m.update({"patient": pid, "group": g, "idx": i, "file": fname, "start": st, "border": border_distance(st, win, seiz)})
                rows.append(m)
        print(f"[{pid}] {sum(len(v) for v in s['grp'].values())} windows measured", flush=True)
    # 3) report
    import csv

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".windows.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    G = {g: [r for r in rows if r["group"] == g] for g in ("FA", "TP", "FN", "BG")}
    arr = lambda g, k: np.array([r[k] for r in G[g]], dtype=float)
    bg_emg90, bg_line90 = np.percentile(arr("BG", "emg"), 90), np.percentile(arr("BG", "line"), 90)
    buckets = {
        "within 120 s of a seizure border": lambda r: r["border"] <= SZ_NEAR_SEC,
        f"single-channel dominance (ratio > {DOM_RATIO:g} or top-1 share > {DOM_SHARE:g})": lambda r: r["dom_ratio"] > DOM_RATIO or r["top1_share"] > DOM_SHARE,
        "flatline (a channel with std < 1e-3 uV)": lambda r: r["flat"] > 0,
        "rail clipping at the plan's 500 uV": lambda r: r["rail500"] > 0,
        "rail clipping at 1000 uV (stricter, added)": lambda r: r["rail1000"] > 0,
        f"high-frequency EMG ratio > background p90 ({bg_emg90:.3f})": lambda r: r["emg"] > bg_emg90,
        f"line-noise ratio > background p90 ({bg_line90:.4f})": lambda r: r["line"] > bg_line90,
        f"isolated second (transient > {TRANSIENT:g})": lambda r: r["transient"] > TRANSIENT,
    }
    pct = lambda g, f: 100.0 * np.mean([f(r) for r in G[g]]) if G[g] else float("nan")
    md = [f"## False-alarm autopsy: {a.name} (single-window M3, tau {a.tau:g}, test slice, {len(files)} patients)\n",
          "Windows measured: " + ", ".join(f"{g} {len(G[g])}" for g in G) + ". Raw unfiltered 8 s waveforms, scalp bipolar channels." + (f" Channel fallback (all recorded EEG channels, no scalp-pair names found) in: {', '.join(sorted(fallback))}." if fallback else "") + "\n",
          "### Continuous metrics, median [p90]\n", "| metric | FA (false alarm) | TP (true seizure caught) | FN (seizure missed) | BG (background) |", "|---|---|---|---|---|"]
    for k, lab in (("border", "seconds to nearest seizure border"), ("dom_ratio", "max/median channel variance"), ("top1_share", "top-1 channel variance share"), ("top2_share", "top-2 channel variance share"),
                   ("emg", "EMG ratio 25-45 / 1-25 Hz"), ("line", "line ratio 58-62 Hz / total"), ("transient", "max/median 1 s RMS")):
        cells = []
        for g in ("FA", "TP", "FN", "BG"):
            v = arr(g, k); v = v[np.isfinite(v)]
            cells.append(f"{np.median(v):.3g} [{np.percentile(v, 90):.3g}]" if len(v) else "n/a")
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    md += ["", "### Bucket percentages (share of windows in the bucket)\n", "| bucket | FA | TP | FN | BG | FA minus BG |", "|---|---|---|---|---|---|"]
    for lab, f in buckets.items():
        v = {g: pct(g, f) for g in G}
        md.append(f"| {lab} | {v['FA']:.1f}% | {v['TP']:.1f}% | {v['FN']:.1f}% | {v['BG']:.1f}% | {v['FA'] - v['BG']:+.1f} |")
    dom = lambda r: r["dom_ratio"] > DOM_RATIO or r["top1_share"] > DOM_SHARE
    chan_lit = lambda r: dom(r) or r["flat"] > 0 or r["rail500"] > 0  # the plan's literal "outlier channel"
    chan = lambda r: dom(r) or r["flat"] > 0 or r["rail1000"] > 0  # the same with the stricter rail cut-off
    sec = lambda r: r["transient"] > TRANSIENT
    ch_fa, se_fa, ch_bg, se_bg = pct("FA", chan), pct("FA", sec), pct("BG", chan), pct("BG", sec)
    cl_fa, cl_bg = pct("FA", chan_lit), pct("BG", chan_lit)
    md += ["", "### Part 3 trigger (the plan: >= 25% of false alarms driven by an outlier channel or an outlier second)\n",
           f"- outlier channel, plan-literal (dominance, flat, or rail at 500 uV): {cl_fa:.1f}% of false alarms (background {cl_bg:.1f}%)",
           f"- outlier channel with the stricter rail cut-off (dominance, flat, or rail at 1000 uV): {ch_fa:.1f}% of false alarms (background {ch_bg:.1f}%)",
           f"- outlier second (transient): {se_fa:.1f}% of false alarms (background {se_bg:.1f}%)",
           f"- trigger {'MET' if max(cl_fa, se_fa) >= 25.0 else 'NOT met'} on the plan's literal rule ({max(cl_fa, se_fa):.1f}% >= 25%); with the stricter rail cut-off {'MET' if max(ch_fa, se_fa) >= 25.0 else 'NOT met'}; "
           f"excess over background: channel {ch_fa - ch_bg:+.1f} (literal {cl_fa - cl_bg:+.1f}), second {se_fa - se_bg:+.1f} points. A share that is as high in background as in false alarms does not mean the outlier drives the false alarms."]
    md += ["", f"### Per patient, false alarms only ({', '.join(TOP_PATIENTS)} are the plan's top-4; the table lists every patient with false alarms)\n",
           "| patient | FA windows | median border (s) | within 120 s | outlier channel | outlier second | median EMG ratio | median transient |", "|---|---|---|---|---|---|---|---|"]
    for pid in sorted({r["patient"] for r in G["FA"]}, key=lambda q: (q not in TOP_PATIENTS, q)):
        R = [r for r in G["FA"] if r["patient"] == pid]
        md.append(f"| {pid}{' *' if pid in TOP_PATIENTS else ''} | {len(R)} | {np.median([r['border'] for r in R]):.0f} | {100 * np.mean([r['border'] <= SZ_NEAR_SEC for r in R]):.0f}% | "
                  f"{100 * np.mean([chan(r) for r in R]):.0f}% | {100 * np.mean([sec(r) for r in R]):.0f}% | {np.median([r['emg'] for r in R]):.3g} | {np.median([r['transient'] for r in R]):.3g} |")
    a.out.write_text("\n".join(md) + "\n"); print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
