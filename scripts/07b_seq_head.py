#!/usr/bin/env python3
"""#1 causal 64 s sequence head, strictly leave-one-subject-out, then the unchanged SteadyState pipeline (M1 naive probe, M2 anchored patch, primary gate -> M3) on the 128-d sequence latent.

Pre-registered before any run (not tuned on test):
  window sequence   [t-7 .. t] (8 x 8 s = 64 s); steps before a recording start are filled with that recording's first window (a new recording starts when the gap is > 9 s OR the file index changes): no cross-file bleed, no future window.
  features          h_last (768)   [arm 'seq']   or   h_last + the 9 artifact scalars (07a)   [arm 'seq_art'];  per-dimension z-score from the 17 reference patients only (artifact columns clipped to +-8 after z-scoring).
  model             Linear(D_in,128) -> LayerNorm -> GELU -> Dropout(0.25) applied per step; one UNIDIRECTIONAL GRU(128,128); the last step's output is the latent u_t; Linear(128,2) is the global head. ~200 K parameters.
  training          the 17 other usable patients only. Every seizure window plus 30 000 random non-seizure windows per epoch (each non-seizure weighted to stand for the full set); class weight (N_neg/N_pos)^0.5 on the seizure class (the baseline head's class-balance beta);
                    AdamW lr 2e-3, wd 1e-2, cosine over 10 epochs, batch 256, grad-clip 1; early stopping (patience 3) on weighted validation loss over 2 held-out REFERENCE patients; never the target.
  SteadyState       the frozen network is M0 (its logits are the base). u_t is z-scored with the references' (in-sample) mean / std; the anchor statistics come from the references' u_t. M1 = fit_naive_probe, M2 = fit_anchored_patch on the same fit /
                    select slices, M3 = the primary gate on the certify slice (unchanged policy). Scores are saved in the 06a format (prefix 'single') so 06b / 07c read them unchanged."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_naive_probe
from steadystate.splits import split_subject

SEQ = 8


def load_bm():
    spec = importlib.util.spec_from_file_location("bm", Path(__file__).with_name("02_run_benchmark.py"))
    m = importlib.util.module_from_spec(spec); sys.modules["bm"] = m; spec.loader.exec_module(m)  # type: ignore[union-attr]
    return m


def seq_index(ts: np.ndarray, sess: np.ndarray) -> np.ndarray:
    """[n, 8] indices of the causal sequence of every window; left-padded with the recording's first window."""
    new = np.r_[True, (np.diff(ts) > 9.0) | (np.diff(sess) != 0)]
    ss = np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))
    t = np.arange(len(ts))[:, None]
    return np.maximum(t - (SEQ - 1) + np.arange(SEQ)[None, :], ss[:, None])


class SeqNet(nn.Module):
    def __init__(self, d_in: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25))
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.head = nn.Linear(128, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(self.proj(x))
        u = out[:, -1]
        return u, self.head(u)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", type=Path, default=Path.home() / "steadystate-data/combined/universal-brain/chb-mit")
    ap.add_argument("--artifacts-dir", type=Path, default=Path.home() / "steadystate-data/artifacts/chb-mit")
    ap.add_argument("--usable-from", type=Path, default=Path.home() / "steadystate-data/results/eng/ub_scores_s1")
    ap.add_argument("--arm", choices=["seq", "seq_art"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    bm = load_bm()
    shards, manifest = bm.load_cohort(a.embeddings_dir)
    usable = {f.stem for f in a.usable_from.glob("chb*.npz")}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    policy = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)
    P = []
    for s in shards:
        if s.subject_id not in usable:
            continue
        o = np.argsort(s.timestamp_sec, kind="stable"); ts, y = s.timestamp_sec[o], s.y[o]
        x = s.h_last[o].astype(np.float32)
        if a.arm == "seq_art":
            art = np.load(a.artifacts_dir / f"{s.subject_id}.npz")["feats"][o]
            x = np.concatenate([x, art], axis=1)
        P.append({"id": s.subject_id, "ts": ts, "y": y, "x": x, "sess": s.session_id[o]})
        P[-1]["idx"] = seq_index(ts, P[-1]["sess"])
    d_in = P[0]["x"].shape[1]; n_img = 768
    print(f"arm {a.arm}: {len(P)} patients, d_in {d_in}", flush=True)
    for i, tg in enumerate(P):
        out_path = a.out_dir / f"{tg['id']}.npz"
        if out_path.exists() or (a.patients and tg["id"] not in a.patients):
            continue
        sp = split_subject("events", tg["ts"], tg["y"], np.zeros(len(tg["y"]), int), 1, None)
        refs = [j for j in range(len(P)) if j != i]
        val = [refs[(2 * i) % len(refs)], refs[(2 * i + 1) % len(refs)]]; trn = [j for j in refs if j not in val]
        allref = np.concatenate([P[j]["x"] for j in refs]); mu, sd = allref.mean(0), allref.std(0) + 1e-6; del allref
        def z(x):
            xz = (x - mu) / sd
            if a.arm == "seq_art":
                xz[:, n_img:] = np.clip(xz[:, n_img:], -8, 8)
            return xz.astype(np.float32)
        def pack(js):
            xs, ix, ys, off = [], [], [], 0
            for j in js:
                xs.append(z(P[j]["x"])); ix.append(P[j]["idx"] + off); ys.append(P[j]["y"]); off += len(P[j]["y"])
            return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ix)), torch.from_numpy(np.concatenate(ys))
        Xt, It, Yt = pack(trn); Xv, Iv, Yv = pack(val)
        pos, neg = np.where(Yt.numpy() == 1)[0], np.where(Yt.numpy() == 0)[0]
        w1 = float((len(neg) / max(len(pos), 1)) ** 0.5); rng = np.random.default_rng(1234 + i); torch.manual_seed(1234 + i)
        vpos, vneg = np.where(Yv.numpy() == 1)[0], np.where(Yv.numpy() == 0)[0]; vneg_s = rng.choice(vneg, size=min(len(vneg), max(len(vneg) // 5, 1)), replace=False)
        v_idx = np.concatenate([vpos, vneg_s]); v_w = torch.tensor(np.where(Yv.numpy()[v_idx] == 1, w1, len(vneg) / len(vneg_s)), dtype=torch.float32)
        net = SeqNet(d_in); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2); EP = 10
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
        def wloss(logit, y, w):
            return (nn.functional.cross_entropy(logit, y, reduction="none") * w).sum() / w.sum()
        best, best_state, bad = 1e9, None, 0
        for ep in range(EP):
            net.train(); m = min(30000, len(neg)); sel = np.concatenate([pos, rng.choice(neg, size=m, replace=False)]); rng.shuffle(sel)
            wts = torch.tensor(np.where(Yt.numpy()[sel] == 1, w1, len(neg) / m), dtype=torch.float32)
            for b in range(0, len(sel), 256):
                bi = sel[b : b + 256]; xb = Xt[It[bi]]
                _, lg = net(xb); loss = wloss(lg, Yt[bi], wts[b : b + 256])
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            sched.step(); net.eval()
            with torch.no_grad():
                vl = 0.0
                for b in range(0, len(v_idx), 2048):
                    bi = v_idx[b : b + 2048]; _, lg = net(Xv[Iv[bi]]); vl += float((nn.functional.cross_entropy(lg, Yv[bi], reduction="none") * v_w[b : b + 2048]).sum())
                vl /= float(v_w.sum())
            if vl < best - 1e-4:
                best, bad = vl, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 3:
                    break
        net.load_state_dict(best_state); net.eval()
        def run(x, idx, chunk=4096):
            us, ls = [], []
            with torch.no_grad():
                for b in range(0, len(idx), chunk):
                    u, lg = net(torch.from_numpy(x)[torch.from_numpy(idx[b : b + chunk])]); us.append(u.numpy()); ls.append(lg.numpy())
            return np.concatenate(us), np.concatenate(ls).astype(np.float64)
        Xtg = z(tg["x"]); U, S = run(Xtg, tg["idx"])
        ref_u = []
        for j in refs:   # anchor statistics from the references' latents (in-sample for the network: stated in the docstring)
            keep = np.arange(0, len(P[j]["y"]), 4)
            ref_u.append(run(z(P[j]["x"]), P[j]["idx"][keep])[0])
        ref_u = np.concatenate(ref_u); umu, usd = ref_u.mean(0), ref_u.std(0) + 1e-6
        Uz = (U - umu) / usd; anchor = compute_anchor_stats((ref_u - umu) / usd)
        sm = lambda s_: np.exp(s_ - s_.max(1, keepdims=True)) / np.exp(s_ - s_.max(1, keepdims=True)).sum(1, keepdims=True)
        y = tg["y"]
        p0 = {k: sm(S[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
        m1 = fit_naive_probe(S[sp.fit], Uz[sp.fit], y[sp.fit], 2)
        p1 = {"sel": m1.predict_proba(S[sp.select], Uz[sp.select]), "tst": m1.predict_proba(S[sp.test], Uz[sp.test])}
        m2 = fit_anchored_patch(S[sp.fit], Uz[sp.fit], y[sp.fit], 2, anchor=anchor, s_base_val=S[sp.select], h_val=Uz[sp.select], y_val=y[sp.select], critical_classes=(1,))
        p2 = {k: m2.predict_proba(S[ix], Uz[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
        cert = certify_patch(p0["cer"], p2["cer"], y[sp.certify], 2, ["non_seizure", "seizure"], policy)
        p3 = p2 if cert.passed else p0
        res = {"ts_sel": tg["ts"][sp.select], "y_sel": y[sp.select], "ts_tst": tg["ts"][sp.test], "y_tst": y[sp.test], "ts_cer": tg["ts"][sp.certify], "y_cer": y[sp.certify], "window_sec": np.asarray(float(manifest.get("window_sec", 8.0))), "single_gate_passed": np.asarray(int(cert.passed))}
        for head, pp in (("m0", p0), ("m1", p1), ("m3", p3)):
            for sl in ("sel", "tst"):
                res[f"single_{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
        np.savez_compressed(out_path, **res)
        print(f"[done] {tg['id']} epochs {ep + 1} best val {best:.4f} gate {int(cert.passed)} test windows {len(sp.test)}", flush=True)


if __name__ == "__main__":
    main()
