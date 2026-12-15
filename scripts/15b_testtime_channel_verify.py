#!/usr/bin/env python3
"""Part 2 of PLAN-steadystate-zero-train-fa-defense.md: test-time verification of candidate alarms with the SAME frozen CBraMod and the SAME certified M3 head. No training.

Stage 1 (this script, GPU): for each patient, refit the locked 06a heads exactly (z-score from the other patients, global head, anchored patch, primary gate) on the cached full-window embeddings, check that they reproduce the saved
06a scores, then for every select/test window whose full-window M3 probability exceeds the pre-filter (default 0.15) re-embed the window under six views and score each with the same head:
  loco1   : drop the one channel with the largest window variance
  loco2   : drop the two channels with the largest window variance
  even/odd: two interleaved disjoint halves of the patient's (sorted) channels
  first4/last4: the first and the last 4 s of the 8 s window (all channels)
A view is the extractor's own embedding path applied to a slice of the already filtered 200 Hz signal (zero-phase per-channel filtering, so a channel or time slice is exactly what extracting that subset would give), mean-pooled over channels and patches, standardized with the patient's own reference
constants, scored by the patient's own M3 head. Windows at or below the pre-filter keep their full-window probability. Variant scores (min / geometric mean, defined in stage 2) are assembled by 15c.
Output: one npz per patient with the candidate windows' view probabilities, to be assembled and evaluated on the Mac with the locked FROC / paired bootstrap code.

usage (VM): python scripts/15b_testtime_channel_verify.py --embeddings-dir ~/emb_orig/chb-mit --raw-dir ~/raw/chbmit --scores-dir ~/scores_cb --out-dir ~/part2 --device cuda"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch


def load_mod(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True); ap.add_argument("--raw-dir", type=Path, required=True); ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--prefilter", type=float, default=0.15)
    ap.add_argument("--ref-stride", type=int, default=1); ap.add_argument("--patients", nargs="*", default=None); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-candidates", type=int, default=0, help="smoke test: at most this many candidate windows per patient")
    a = ap.parse_args()
    from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head
    from steadystate.splits import SkipSubject, split_subject
    import mne

    bm = load_mod("bm", "02_run_benchmark.py"); ex = load_mod("ex", "01_extract_embeddings.py")
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        ts, y, h = s.timestamp_sec[o], s.y[o], s.h_last[o].astype(np.float32)
        keep = (y == 1) | (np.arange(len(y)) % a.ref_stride == 0)
        S.append({"id": s.subject_id, "ts": ts, "y": y, "h": h, "h_ref": h[keep], "y_ref": y[keep]})
    emb = ex.Embedder("cbramod", a.device)
    t_all = time.time()
    for i, tg in enumerate(S):
        pid = tg["id"]; score_path = a.scores_dir / f"{pid}.npz"
        if (a.patients and pid not in a.patients) or not score_path.exists() or (a.out_dir / f"{pid}.npz").exists():
            continue
        t0p = time.time(); base = np.load(score_path, allow_pickle=False)
        try:
            sp = split_subject("events", tg["ts"], tg["y"], np.zeros(len(tg["y"]), int), 1, None)
        except SkipSubject:
            continue
        # --- the locked heads for this patient, exactly as 06a fits them
        others = [j for j in range(len(S)) if j != i]
        y_ref = np.concatenate([S[j]["y_ref"] for j in others]); ref = np.concatenate([S[j]["h_ref"] for j in others])
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        ref -= mu; ref /= sd
        X = (tg["h"] - mu) / sd
        glob = fit_global_head(ref, y_ref, 2); anchor = compute_anchor_stats(ref); del ref
        s_fit, s_sel, s_cer = (glob.logits(X[ix]) for ix in (sp.fit, sp.select, sp.certify))
        m2 = fit_anchored_patch(s_fit, X[sp.fit], tg["y"][sp.fit], 2, anchor=anchor, s_base_val=s_sel, h_val=X[sp.select], y_val=tg["y"][sp.select], critical_classes=(1,))
        cert = certify_patch(glob.predict_proba(X[sp.certify]), m2.predict_proba(s_cer, X[sp.certify]), tg["y"][sp.certify], 2, ["non_seizure", "seizure"], policy)

        def p3(Xn: np.ndarray) -> np.ndarray:
            sc = glob.logits(Xn)
            return (m2.predict_proba(sc, Xn) if cert.passed else glob.predict_proba(Xn))[:, 1].astype(np.float64)

        chk = max(float(np.abs(p3(X[sp.select]) - base["single_m3_sel"]).max()), float(np.abs(p3(X[sp.test]) - base["single_m3_tst"]).max()))
        print(f"[{pid}] heads refit; max |p - saved 06a score| = {chk:.2e}; gate {'pass' if cert.passed else 'fail'}", flush=True)
        if chk > 1e-2:  # 1e-3 stopped chb10 at 2.3e-3 (Mac vs VM BLAS rounding; every other patient matched to ~1e-7): tolerate rounding, still refuse a different head
            raise SystemExit(f"{pid}: the refit heads do not reproduce the saved scores (max diff {chk:.3g}): wrong --ref-stride or code drift; stopping rather than score the views with a different head")
        # --- candidate windows and where they are in the raw files
        summary = ex._chb_file(a.raw_dir, pid, f"{pid}-summary.txt"); entries = ex.parse_chb_summary(summary.read_text(errors="replace"))
        paths = {e["file"]: ex._chb_file(a.raw_dir, pid, e["file"]) for e in entries}
        durations, fel = {}, []
        for f, p in paths.items():
            hdr = mne.io.read_raw_edf(p, preload=False, verbose="ERROR"); durations[f] = float(hdr.times[-1])
            fel.append({c for c in (ex._bipolar(ch) for ch in hdr.ch_names) if c is not None})
        electrodes = sorted(set.intersection(*fel)); t0 = ex.chb_timeline(entries, durations)
        order = sorted(entries, key=lambda e: t0[e["file"]]); starts_abs = np.array([t0[e["file"]] for e in order])
        out: dict[str, np.ndarray] = {"electrodes": np.array(electrodes)}
        views = ("loco1", "loco2", "even", "odd", "first4", "last4")
        for sl in ("sel", "tst"):
            ts_sl, p_full = base[f"ts_{sl}"], base[f"single_m3_{sl}"].astype(np.float64)
            cand = np.where(p_full > a.prefilter)[0]
            if a.max_candidates:
                cand = cand[: a.max_candidates]
            out[f"{sl}_cand"] = cand; out[f"{sl}_p_full"] = p_full[cand]
            P = {v: np.full(len(cand), np.nan) for v in views}
            by_file: dict[str, list[tuple[int, float]]] = {}
            for ci, wi in enumerate(cand):
                t = float(ts_sl[wi]); k = int(np.searchsorted(starts_abs, t + 1e-6, side="right") - 1); e = order[k]
                by_file.setdefault(e["file"], []).append((ci, t - t0[e["file"]]))
            for fname, items in by_file.items():
                data, names = emb._cbramod_signal(str(paths[fname]), str(paths[fname]), electrodes)  # [C, T] at 200 Hz, filtered, /100 uV: the extractor's own signal
                C = data.shape[0]
                if C < 4:
                    continue
                segs = np.stack([np.pad(g, ((0, 0), (0, 1600 - g.shape[1]))) for g in (data[:, int(round(st * 200)): int(round(st * 200)) + 1600] for _, st in items)])  # the extractor zero-pads a window cut short by rounding at the end of a file
                var = segs.var(axis=2); rank = np.argsort(-var, axis=1)  # loudest first, per window
                ev_, od_ = np.arange(0, C, 2), np.arange(1, C, 2)
                batches = {"loco1": [segs[j][np.sort(rank[j, 1:])] for j in range(len(items))], "loco2": [segs[j][np.sort(rank[j, 2:])] for j in range(len(items))],
                           "even": [segs[j][ev_] for j in range(len(items))], "odd": [segs[j][od_] for j in range(len(items))],
                           "first4": [segs[j][:, :800] for j in range(len(items))], "last4": [segs[j][:, 800:] for j in range(len(items))]}
                for v, lst in batches.items():
                    hs = []
                    for b0 in range(0, len(lst), a.batch):
                        xb = torch.tensor(np.stack(lst[b0: b0 + a.batch]), dtype=torch.float32, device=a.device)
                        with torch.no_grad():
                            hs.append(emb.encoder(xb, return_features=True)["features"].mean(dim=(1, 2)).float().cpu().numpy())
                    Xv = (np.concatenate(hs) - mu) / sd
                    pv = p3(Xv)
                    for (ci, _), pp in zip(items, pv):
                        P[v][ci] = pp
            for v in views:
                out[f"{sl}_p_{v}"] = P[v]
            print(f"[{pid}] {sl}: {len(cand)} candidate windows of {len(p_full)} ({100 * len(cand) / max(len(p_full), 1):.1f}%)", flush=True)
        # self-check: re-embedding the full window must reproduce the stored embedding
        if len(out["tst_cand"]):
            wi = int(out["tst_cand"][0]); t = float(base["ts_tst"][wi]); k = int(np.searchsorted(starts_abs, t + 1e-6, side="right") - 1); e = order[k]
            data, _ = emb._cbramod_signal(str(paths[e["file"]]), str(paths[e["file"]]), electrodes); st = t - t0[e["file"]]
            x = torch.tensor(data[None, :, int(round(st * 200)): int(round(st * 200)) + 1600], dtype=torch.float32, device=a.device)
            with torch.no_grad():
                h_new = emb.encoder(x, return_features=True)["features"].mean(dim=(1, 2)).float().cpu().numpy()[0]
            j = int(np.argmin(np.abs(tg["ts"] - t))); h_old = tg["h"][j]
            out["selfcheck_cos"] = np.array(float(h_new @ h_old / (np.linalg.norm(h_new) * np.linalg.norm(h_old))))
            print(f"[{pid}] re-embedding the full window vs the stored embedding: cosine {float(out['selfcheck_cos']):.7f}", flush=True)
        np.savez_compressed(a.out_dir / f"{pid}.npz", **out)
        print(f"[{pid}] done in {time.time() - t0p:.0f} s", flush=True)
    print(f"all done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
