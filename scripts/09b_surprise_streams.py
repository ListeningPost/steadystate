#!/usr/bin/env python3
"""Track A2, stage 1: label-free per-window surprise arms on the cached CHB-MIT embeddings (CPU only).

Per patient (all 24, the 6 with < 4 seizures too) and per window, saves: ts, y, slice (0 fit, 1 select, 2 certify, 3 test, -1 guard/none), p0 / p3 (seizure probability of the LOSO global head / the gated patch; p3 = p0 when the gate refuses or
the patient cannot be split), and the arms
  ent        binary predictive entropy of p3
  mahal      sqrt(h^T (C_anchor + eps I)^-1 h) on the L2-normalised LOSO-z-scored window (C_anchor = the bundle's anchor, fitted on the other subjects)
  mahal_pat  same with C = 0.5 C_anchor + 0.5 C_fit, C_fit = second moment of the target's own FIT-slice windows (labels never used)
  persist    ||z_t - z_{t-1}||_2 / sqrt(D)
  ridge1/4   closed-form Ridge-AR residual ||z_t - W z_{t-k..t-1}|| / sqrt(D)
  jepa       residual of a tiny causal MLP predictor, z_t from z_{t-4..t-1}, L2 loss, trained on unlabeled streams
Ridge-AR and JEPA-Pred are fitted per held-out SUBJECT-GROUP (5 groups, subject i -> group i % 5): a target is never in its own predictor's training data, and the group's z-score statistics come from the other groups only.
Lags never cross a recording gap (> 9 s); a window without a full lag history gets NaN for that arm. Nothing here reads a test slice except to score it; the 4 free baselines add 0 parameters (Ridge-AR / JEPA add ~0.2-1.2 MB)."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head
from steadystate.splits import SkipSubject, split_subject


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


GAP = 9.0  # sleep-edf: set to 31 s in main (30 s epochs)
K_LONG = 4
NG = 5


def seg_start(ts):
    new = np.r_[True, np.diff(ts) > GAP]
    return np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))


def lag_stack(z: np.ndarray, ts: np.ndarray, k: int):
    """rows t with a full k-window history inside the same recording: returns (idx, [n, k*D] of z[t-k..t-1])"""
    ss = seg_start(ts); t = np.arange(len(ts)); ok = (t - k) >= ss
    idx = np.where(ok)[0]
    return idx, np.concatenate([z[idx - j] for j in range(k, 0, -1)], axis=1)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam_rel: float = 1e-2):
    xm, ym = X.mean(0), Y.mean(0)
    Xc = X - xm; Yc = Y - ym
    G = (Xc.T @ Xc).astype(np.float64); G[np.diag_indices_from(G)] += lam_rel * np.trace(G) / G.shape[0]
    W = np.linalg.solve(G, (Xc.T @ Yc).astype(np.float64)).astype(np.float32)
    return W, xm, ym


class Jepa(torch.nn.Module):
    def __init__(self, d: int, k: int, hid: int = 512):
        super().__init__(); self.k, self.d = k, d
        self.net = torch.nn.Sequential(torch.nn.Linear(k * d, hid), torch.nn.GELU(), torch.nn.Linear(hid, d))

    def forward(self, x):
        return x[:, -self.d:] + self.net(x)  # predict the next latent as the last one plus a learned step


def train_jepa(X: np.ndarray, Y: np.ndarray, d: int, epochs: int = 6, seed: int = 0) -> Jepa:
    torch.manual_seed(seed); m = Jepa(d, K_LONG); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y); n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]; loss = ((m(Xt[b]) - Yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--task", choices=["chb", "sleep"], default="chb"); ap.add_argument("--ref-stride", type=int, default=1); ap.add_argument("--pair-stride", type=int, default=4); ap.add_argument("--patients", nargs="*", default=None)
    a = ap.parse_args()
    torch.set_num_threads(6)
    global GAP
    GAP = 9.0 if a.task == "chb" else 31.0
    bm = _load("bm", "02_run_benchmark.py")
    shards, manifest = bm.load_cohort(a.embeddings_dir); a.out_dir.mkdir(parents=True, exist_ok=True)
    option_keys = list(shards[0].option_keys); n_cls = len(option_keys); crit = tuple(int(c) for c in manifest.get("critical_classes", [1]))
    protocol = "events" if a.task == "chb" else "session"
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=crit, min_support_to_gate=3)
    S = []
    for s in shards:
        o = np.argsort(s.timestamp_sec, kind="stable")
        S.append({"id": s.subject_id, "ts": s.timestamp_sec[o], "y": s.y[o], "sess": s.session_id[o], "h": s.h_last[o].astype(np.float32)})
    n_sub = len(S); d = S[0]["h"].shape[1]; group = [i % NG for i in range(n_sub)]
    # ---- group-level predictors (Ridge-AR k=1,4 and JEPA): trained on the other groups, never on the target
    models: dict[int, dict] = {}
    for g in range(NG):
        tr = [j for j in range(n_sub) if group[j] != g]
        allh = np.concatenate([S[j]["h"][::4] for j in tr]); mu, sd = allh.mean(0), allh.std(0) + 1e-6; del allh
        X1, Y1, X4, Y4 = [], [], [], []
        for j in tr:
            z = (S[j]["h"] - mu) / sd; idx1, x1 = lag_stack(z, S[j]["ts"], 1); idx4, x4 = lag_stack(z, S[j]["ts"], K_LONG)
            X1.append(x1[:: a.pair_stride]); Y1.append(z[idx1][:: a.pair_stride]); X4.append(x4[:: a.pair_stride]); Y4.append(z[idx4][:: a.pair_stride])
        X1, Y1, X4, Y4 = (np.concatenate(v).astype(np.float32) for v in (X1, Y1, X4, Y4))
        w1 = ridge_fit(X1, Y1); w4 = ridge_fit(X4, Y4); jm = train_jepa(X4, Y4, d)
        print(f"[group {g}] trained on {len(tr)} subjects, {len(X4)} pairs", flush=True)
        models[g] = {"mu": mu, "sd": sd, "r1": w1, "r4": w4, "jepa": jm}; del X1, Y1, X4, Y4
    # ---- per patient
    for i, tg in enumerate(S):
        out_path = a.out_dir / f"{tg['id']}.npz"
        if out_path.exists() or (a.patients and tg["id"] not in a.patients):
            continue
        ts, y, h = tg["ts"], tg["y"], tg["h"]; n = len(y)
        others = [j for j in range(n_sub) if j != i]
        ref = np.concatenate([S[j]["h"][:: a.ref_stride] for j in others]); y_ref = np.concatenate([S[j]["y"][:: a.ref_stride] for j in others])
        mu, sd = ref.mean(0), ref.std(0) + 1e-6; ref -= mu; ref /= sd
        X = (h - mu) / sd
        glob = fit_global_head(ref, y_ref, n_cls); anchor = compute_anchor_stats(ref); del ref
        P0 = glob.predict_proba(X); p0 = P0[:, 1] if n_cls == 2 else P0
        slc = np.full(n, -1, np.int8); gate = 0; P3 = P0.copy(); fit_idx = None
        try:
            sp = split_subject(protocol, ts, y, tg["sess"], crit[0], None)
            for v, ix in enumerate((sp.fit, sp.select, sp.certify, sp.test)):
                slc[ix] = v
            fit_idx = sp.fit
            s_fit, s_sel, s_cer = (glob.logits(X[ix]) for ix in (sp.fit, sp.select, sp.certify))
            m2 = fit_anchored_patch(s_fit, X[sp.fit], y[sp.fit], n_cls, anchor=anchor, s_base_val=s_sel, h_val=X[sp.select], y_val=y[sp.select], critical_classes=crit)
            p0_cer = glob.predict_proba(X[sp.certify]); p2_cer = m2.predict_proba(s_cer, X[sp.certify])
            cert = certify_patch(p0_cer, p2_cer, y[sp.certify], n_cls, option_keys, policy)
            gate = int(cert.passed)
            if cert.passed:
                P3 = m2.predict_proba(glob.logits(X), X)
        except SkipSubject as why:
            print(f"[no split] {tg['id']}: {why} (0-shot arms only)", flush=True)
        p3 = P3[:, 1] if n_cls == 2 else P3
        eps = 1e-12; Q = np.clip(P3, eps, 1); ent = -(Q * np.log(Q)).sum(1)
        hn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
        C = anchor.covariance + 1e-6 * np.eye(d); L = np.linalg.cholesky(C)
        mahal = np.linalg.norm(np.linalg.solve(L, hn.T), axis=0)
        if fit_idx is not None:
            Cf = (hn[fit_idx].T @ hn[fit_idx]) / len(fit_idx); Cp = 0.5 * anchor.covariance + 0.5 * Cf + 1e-6 * np.eye(d)
            mahal_pat = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(Cp), hn.T), axis=0)
        else:
            mahal_pat = np.full(n, np.nan)
        m = models[group[i]]; z = (h - m["mu"]) / m["sd"]
        ss = seg_start(ts); t = np.arange(n)
        persist = np.full(n, np.nan, np.float32); ok = (t - 1) >= ss; persist[ok] = np.linalg.norm(z[ok] - z[t[ok] - 1], axis=1) / np.sqrt(d)
        r1 = np.full(n, np.nan, np.float32); r4 = np.full(n, np.nan, np.float32); jp = np.full(n, np.nan, np.float32)
        i1, x1 = lag_stack(z, ts, 1); W, xm, ym = m["r1"]; r1[i1] = np.linalg.norm(z[i1] - ((x1 - xm) @ W + ym), axis=1) / np.sqrt(d)
        i4, x4 = lag_stack(z, ts, K_LONG); W, xm, ym = m["r4"]; r4[i4] = np.linalg.norm(z[i4] - ((x4 - xm) @ W + ym), axis=1) / np.sqrt(d)
        with torch.no_grad():
            pr = m["jepa"](torch.from_numpy(x4.astype(np.float32))).numpy()
        jp[i4] = np.linalg.norm(z[i4] - pr, axis=1) / np.sqrt(d)
        np.savez_compressed(out_path, ts=ts, y=y.astype(np.int8), slice=slc, p0=p0.astype(np.float32), p3=p3.astype(np.float32), gate=np.asarray(gate), window_sec=np.asarray(float(manifest.get("window_sec", 8.0))),
                            ent=ent.astype(np.float32), mahal=mahal.astype(np.float32), mahal_pat=mahal_pat.astype(np.float32), persist=persist, ridge1=r1, ridge4=r4, jepa=jp)
        print(f"[done] {tg['id']} n={n} gate={gate}", flush=True); del X, hn, z
    print("all done", flush=True)


if __name__ == "__main__":
    main()
