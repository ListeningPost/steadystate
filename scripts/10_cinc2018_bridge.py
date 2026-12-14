#!/usr/bin/env python3
"""HypothesisBridge on a multi-event clinical polysomnography benchmark: PhysioNet / CinC 2018 (open access, no data-use agreement), 50 deterministic subjects, frozen CBraMod embeddings, CPU.

  prepare  per subject: verify the record's files against the dataset's SHA256SUMS.txt, read 6 EEG channels (F3-M2 F4-M1 C3-M2 C4-M1 O1-M2 O2-M1, 200 Hz; a constant / disconnected channel is dropped and recorded), cut 30 s epochs,
           label each with its AASM stage (majority of the per-sample annotation, epochs mostly 'undefined' dropped) and with the events overlapping it for >= 1 s, write a templated statement such as
           "Stage N2 sleep. Respiratory effort-related arousal. Hypopnea.", and embed the epoch with frozen CBraMod (BSD-3-Clause). Only embeddings, labels and statements are written; no EEG samples leave the raw folder.
  eval     5-fold subject CV over the 50 subjects (40 train: unlabeled pool, text corpus and the k paired epochs; 10 held-out test subjects), k in {10, 25, 50}, 5 random draws of the k pairs. Text embeddings: sentence-transformers/all-MiniLM-L6-v2
           (Apache-2.0), mean-pooled, L2-normalised. Reports (1) retrieval quality of the ridge / RBF bridge against an M0 stage head fitted on ALL labeled train epochs, (2) SteadyState + bridge: the conformal controller on the 5-stage head, accuracy on the
           confident windows and top-5 hypothesis coverage on the abstained ones.
The bridge returns hypotheses, never a diagnosis. Research artifact, not a medical device."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EEG = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1"]
FS, EPOCH_SEC = 200, 30
STAGES = ["W", "N1", "N2", "N3", "R"]
STAGE_ARRAYS = ["wake", "nonrem1", "nonrem2", "nonrem3", "rem"]
EVENT_TEXT = {"arousal_spontaneous": "Spontaneous arousal", "arousal_rera": "Respiratory effort-related arousal", "arousal_limbmovement": "Limb movement arousal", "arousal_bruxism": "Bruxism arousal",
              "resp_hypopnea": "Hypopnea", "resp_obstructiveapnea": "Obstructive apnea", "resp_centralapnea": "Central apnea", "resp_mixedapnea": "Mixed apnea"}
EVENT_KEYS = list(EVENT_TEXT)
STAGE_TEXT = {"W": "Stage W wake.", "N1": "Stage N1 sleep.", "N2": "Stage N2 sleep.", "N3": "Stage N3 sleep.", "R": "Stage R sleep."}
TEXT_MODEL, TEXT_REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def statement(stage: str, events: list[str]) -> str:
    return " ".join([STAGE_TEXT[stage]] + [EVENT_TEXT[e] + "." for e in EVENT_KEYS if e in events])


def read_events(rec: Path) -> tuple[list[tuple[str, int, int]], dict[str, int]]:
    import wfdb

    a = wfdb.rdann(str(rec), "arousal"); open_at: dict[str, int] = {}; out = []; unknown: dict[str, int] = {}
    for s, note in zip(a.sample.tolist(), a.aux_note):
        if note.startswith("("):
            open_at[note[1:]] = s
        elif note.endswith(")"):
            k = note[:-1]
            if k in open_at:
                st = open_at.pop(k)
                if k in EVENT_TEXT:
                    out.append((k, st, s))
                else:
                    unknown[k] = unknown.get(k, 0) + 1
    return out, unknown


def prepare(a) -> None:
    import h5py
    import mne
    import scipy.io as sio

    sums = {l.split()[1]: l.split()[0] for l in (a.raw_dir / "SHA256SUMS.txt").read_text().splitlines() if l.strip()}
    ids = [x.strip() for x in (a.raw_dir / "cinc_first50.txt").read_text().split() if x.strip()][: a.limit]
    emb_mod = _load("emb", "01_extract_embeddings.py"); emb = emb_mod.Embedder("cbramod", "cpu"); a.out_dir.mkdir(parents=True, exist_ok=True)
    unknown_all: dict[str, int] = {}
    for rid in ids:
        out_path = a.out_dir / f"{rid}.npz"
        if out_path.exists():
            continue
        rec = a.raw_dir / "training" / rid / rid
        for suffix in (".mat", ".hea", ".arousal", "-arousal.mat"):
            f = Path(str(rec) + suffix); want = sums[f"training/{rid}/{rid}{suffix}"]
            if sha256(f) != want:
                raise SystemExit(f"checksum mismatch: {f}")
        hdr = Path(str(rec) + ".hea").read_text().splitlines()
        gains = {l.split()[-1]: (l.split()[2], int(l.split()[3]), int(l.split()[4])) for l in hdr[1:] if l.strip()}  # (gain, ADC resolution, ADC zero)
        val = sio.loadmat(str(rec) + ".mat")["val"]
        names = [l.split()[-1] for l in hdr[1:] if l.strip()]
        idx = [names.index(c) for c in EEG]
        for c in EEG:
            if gains[c] != ("1/uV", 16, 0):
                raise SystemExit(f"{rid}: unexpected gain/resolution {gains[c]} for {c}")
        sig = val[idx].astype(np.float64)  # microvolts (gain 1/uV, baseline 0)
        keep = [i for i in range(len(EEG)) if sig[i].std() > 1e-3]
        dropped = [EEG[i] for i in range(len(EEG)) if i not in keep]
        if len(keep) < 4:
            print(f"[skip] {rid}: only {len(keep)} live EEG channels", flush=True); continue
        with h5py.File(str(rec) + "-arousal.mat", "r") as f:
            st = np.stack([np.asarray(f["data"]["sleep_stages"][k]).reshape(-1) for k in STAGE_ARRAYS + ["undefined"]])
        n = min(sig.shape[1], st.shape[1]) // (FS * EPOCH_SEC); L = FS * EPOCH_SEC
        events, unk = read_events(rec)
        for k, v in unk.items():
            unknown_all[k] = unknown_all.get(k, 0) + v
        raw = mne.io.RawArray(sig[keep] * 1e-6, mne.create_info([f"EEG {EEG[i]}" for i in keep], FS, "eeg"), verbose="ERROR")
        H, stage_ix, stmts, evmask, starts = [], [], [], [], []
        ep = [(j * EPOCH_SEC) for j in range(n)]
        lab = np.array([st[:5, j * L:(j + 1) * L].sum(1).argmax() if st[5, j * L:(j + 1) * L].mean() < 0.5 and st[:5, j * L:(j + 1) * L].sum() > 0 else -1 for j in range(n)])
        for b0 in range(0, n, 32):
            bs = ep[b0:b0 + 32]
            h, _ = emb.embed(raw, [float(x) for x in bs], float(EPOCH_SEC), cache_key=f"cinc-{rid}")
            H.append(h)
        H = np.concatenate(H)
        for j in range(n):
            if lab[j] < 0:
                continue
            t0, t1 = j * L, (j + 1) * L
            evs = sorted({k for k, s, e in events if min(e, t1) - max(s, t0) >= FS})
            stage_ix.append(lab[j]); stmts.append(statement(STAGES[lab[j]], evs)); evmask.append([k in evs for k in EVENT_KEYS]); starts.append(j * EPOCH_SEC)
        sel = np.array([j for j in range(n) if lab[j] >= 0])
        np.savez_compressed(out_path, h=H[sel].astype(np.float32), stage=np.array(stage_ix, np.int8), events=np.array(evmask, bool), statements=np.array(stmts), start_sec=np.array(starts, np.float64),
                            subject_id=rid, dropped_channels=np.array(dropped, dtype="<U8"), encoder_id=emb.encoder_id, encoder_sha256=emb.sha)
        print(f"[saved] {rid}: {len(sel)} epochs, dropped {dropped or 'none'}", flush=True)
    if unknown_all:
        print("[note] event types not in the statement vocabulary (ignored):", unknown_all)


def text_embed(texts: list[str]) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REV); mdl = AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_REV).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt"); h = mdl(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float(); e = (h * m).sum(1) / m.sum(1).clamp(min=1); out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.concatenate(out).astype(np.float64)


def parse_stage(text: str) -> int:
    for i, s in enumerate(STAGES):
        if text.startswith(f"Stage {s} "):
            return i
    return -1


def parse_events(text: str) -> np.ndarray:
    return np.array([EVENT_TEXT[k] + "." in text for k in EVENT_KEYS], bool)


def balanced_acc(y, p, n=5):
    r = [np.mean(p[y == c] == c) for c in range(n) if (y == c).any()]
    return float(np.mean(r))


def micro_macro_f1(Y, P):
    tp, fp, fn = (Y & P).sum(0), (~Y & P).sum(0), (Y & ~P).sum(0)
    micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    f = [2 * tp[k] / (2 * tp[k] + fp[k] + fn[k]) for k in range(Y.shape[1]) if (Y[:, k].sum() + P[:, k].sum()) > 0 and Y[:, k].sum() > 0]
    return float(micro), float(np.mean(f)) if f else float("nan")


def evaluate(a) -> None:
    from steadystate import AdaptiveConformalRiskController, HypothesisBridge, fit_global_head
    files = sorted(a.emb_dir.glob("*.npz")); S = [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in files]
    uniq = sorted({t for s in S for t in s["statements"].tolist()}); T = dict(zip(uniq, text_embed(uniq)))
    stmt_stage = {t: parse_stage(t) for t in uniq}; stmt_ev = {t: parse_events(t) for t in uniq}
    md = [f"# HypothesisBridge on CinC 2018: {len(S)} subjects, {sum(len(s['stage']) for s in S)} epochs, {len(uniq)} distinct statements\n"]
    md.append("Research artifact, not a medical device. Hypotheses retrieved for a person or a model to weigh; not diagnoses.\n")
    folds = [[i for i in range(len(S)) if i % 5 == f] for f in range(5)]; rows = {}; syn = []
    for f, test in enumerate(folds):
        train = [i for i in range(len(S)) if i not in test]
        Htr = np.concatenate([S[i]["h"] for i in train]).astype(np.float64); Ttr = [t for i in train for t in S[i]["statements"].tolist()]; ytr = np.concatenate([S[i]["stage"] for i in train]).astype(int)
        Etr = np.stack([T[t] for t in Ttr]); mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
        head = fit_global_head((Htr - mu) / sd, ytr, 5)
        Hte = np.concatenate([S[i]["h"] for i in test]).astype(np.float64); yte = np.concatenate([S[i]["stage"] for i in test]).astype(int)
        Tte = [t for i in test for t in S[i]["statements"].tolist()]
        in_corpus = np.array([t in set(Ttr) for t in Tte]); evte = np.stack([stmt_ev[t] for t in Tte])
        P0 = head.predict_proba((Hte - mu) / sd); rows.setdefault(("M0", 0), []).append({"bal": balanced_acc(yte, P0.argmax(1)), "top2": float(np.mean([y in np.argsort(-p)[:2] for y, p in zip(yte, P0)]))})
        for k in a.ks:
            for d in range(a.draws):
                rng = np.random.default_rng(1000 * f + 10 * k + d); pick = rng.choice(len(Htr), k, replace=False)
                for kern in ("ridge", "rbf"):
                    br = HypothesisBridge.fit(Htr[pick], Etr[pick], h_pool=Htr, corpus_texts=Ttr, corpus_embs=Etr, kernel=kern, gamma=1.0)
                    hy = br.hypotheses(Hte, top_k=5); top1 = [h[0][0] for h in hy]; pred_stage = np.array([stmt_stage[t] for t in top1])
                    Pev = np.stack([stmt_ev[t] for t in top1]); mi, ma = micro_macro_f1(evte, Pev)
                    rows.setdefault((kern, k), []).append({"bal": balanced_acc(yte, pred_stage), "top5_stage": float(np.mean([y in {stmt_stage[t] for t, _ in h} for y, h in zip(yte, hy)])),
                                                           "top5_stmt": float(np.mean([t in {x for x, _ in h} for t, h, c in zip(Tte, hy, in_corpus) if c])) if in_corpus.any() else float("nan"), "in_corpus": float(in_corpus.mean()), "f1_micro": mi, "f1_macro": ma})
                    if kern == a.syn_kernel and k == a.syn_k:
                        # SteadyState + bridge on the 5-stage head: per held-out subject, the first 20% of its epochs calibrate the conformal controller, the rest is the stream
                        off = 0
                        for i in test:
                            n = len(S[i]["stage"]); sl = slice(off, off + n); off += n; c = max(int(0.2 * n), 50)
                            ctl = AdaptiveConformalRiskController(alpha_target=0.05, gamma=0.01); ctl.calibrate(P0[sl][:c], yte[sl][:c]); r = ctl.evaluate_stream(P0[sl][c:], yte[sl][c:])
                            ab = r.abstained; ys, hs, ts = yte[sl][c:], hy[sl][c:], Tte[sl][c:]; corr = P0[sl][c:].argmax(1) == ys
                            syn.append({"n": len(ys), "abstain": float(ab.mean()), "acc_conf": float(corr[~ab].mean()) if (~ab).any() else float("nan"), "acc_all": float(corr.mean()),
                                        "stage_cov_abst": float(np.mean([y in {stmt_stage[t] for t, _ in h} for y, h, b in zip(ys, hs, ab) if b])) if ab.any() else float("nan"),
                                        "stmt_cov_abst": float(np.mean([t in {x for x, _ in h} for t, h, b in zip(ts, hs, ab) if b and t in set(Ttr)])) if any(b and t in set(Ttr) for t, b in zip(ts, ab)) else float("nan")})
    def agg(lst, key):
        v = np.array([r[key] for r in lst], float); return f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}"
    md.append("## Retrieval quality (held-out subjects; mean ± sd over 5 folds x 5 draws)\n\n| method | k pairs | Top-1 stage balanced acc | Top-5 stage hit | Top-5 statement hit* | event F1 micro | event F1 macro |\n|---|---|---|---|---|---|---|")
    m0 = rows[("M0", 0)]
    md.append(f"| M0 stage head (all labeled train epochs, no text) | all | {agg(m0, 'bal')} | (top-2: {agg(m0, 'top2')}) | - | - | - |")
    for kern in ("ridge", "rbf"):
        for k in a.ks:
            r = rows[(kern, k)]; md.append(f"| bridge {kern} | {k} | {agg(r, 'bal')} | {agg(r, 'top5_stage')} | {agg(r, 'top5_stmt')} | {agg(r, 'f1_micro')} | {agg(r, 'f1_macro')} |")
    r0 = rows[(a.syn_kernel, a.syn_k)]
    md.append(f"\n*statement hit is over held-out epochs whose exact statement occurs in the train corpus ({np.mean([r['in_corpus'] for r in r0]):.1%} of test epochs).\n")
    if syn:
        md.append(f"## SteadyState + bridge ({a.syn_kernel}, k={a.syn_k}); conformal alpha_target 0.05 on the 5-stage head\n")
        ab = np.array([s["abstain"] for s in syn]); w = np.array([s["n"] for s in syn], float)
        md.append(f"- windows handled directly on CPU (not abstained): {100 * (1 - np.average(ab, weights=w)):.1f}%, accuracy on them {np.nanmean([s['acc_conf'] for s in syn]):.3f} (all windows: {np.nanmean([s['acc_all'] for s in syn]):.3f})")
        md.append(f"- escalated (abstained) windows: {100 * np.average(ab, weights=w):.1f}%; the true stage is among the top-5 hypotheses for {np.nanmean([s['stage_cov_abst'] for s in syn]):.3f} of them, the exact true statement for {np.nanmean([s['stmt_cov_abst'] for s in syn]):.3f} (over those whose statement is in the corpus); means over held-out subjects.\n")
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--raw-dir", type=Path, required=True); p.add_argument("--out-dir", type=Path, required=True); p.add_argument("--limit", type=int, default=None)
    e = sub.add_parser("eval"); e.add_argument("--emb-dir", type=Path, required=True); e.add_argument("--report", type=Path, required=True)
    e.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50]); e.add_argument("--draws", type=int, default=5); e.add_argument("--syn-kernel", default="ridge"); e.add_argument("--syn-k", type=int, default=50)
    a = ap.parse_args(); prepare(a) if a.cmd == "prepare" else evaluate(a)


if __name__ == "__main__":
    main()
