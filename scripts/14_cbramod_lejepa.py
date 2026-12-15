#!/usr/bin/env python3
"""Track FA4 (PLAN-steadystate-false-alarms-jepa.md): Good-View disjoint-channel LeJEPA adaptation of the 4.9M CBraMod. UNLABELED, label-free, and the labeled CHB-MIT recordings are never touched in Stage 4a.

Idea. A single-electrode pop or a local muscle burst is a nuisance that lives in a few channels, while the physiological state a window is in is shared by all of them. Two views of one 8 s window that use DISJOINT channel subsets (and two
different 6 s spans of it, always overlapping by at least 4 s) therefore share the state but not the single-lead nuisance. Predicting one view's latent from the other makes the nuisance unpredictable, so the encoder is pushed to drop it.

Per step (Stage 4a: CinC 2018 only, 6 channels split 3 v 3; Sleep-EDF has just 2 EEG channels and is left out of training by default, see --sleep-every):
  online encoder f (init = pretrained CBraMod, pinned revision), EMA target encoder f_bar (momentum 0.996 -> 0.9995, cosine), predictor g (200 -> 200 -> 200, LayerNorm + GELU).
  z_a = f(view a), zbar_b = f_bar(view b), symmetric: L_pred = MSE(g(u_a), sg(ubar_b)) + MSE(g(u_b), sg(ubar_a)), where u = per-batch standardization of z (zero mean, unit spread per dimension; fixed pretrained constants made the first run diverge, see bstd) on held-out windows (fixed constants).
  Whitening regularizer on u from the online encoder (both views): variance hinge mean(relu(1 - std_d)) and off-diagonal covariance sum(C_ij^2, i != j) / D, i.e. the VICReg terms, normalized by the feature dimension. Loss = L_pred + lambda * (L_var + L_cov).
The pretrained embedding is very anisotropic (effective rank about 5 of 200), so the raw whitening term is orders of magnitude larger than L_pred on step 1. lambda is therefore CALIBRATED on the first batch so that lambda * L_reg = 0.25 * L_pred (not dominating), then ramps linearly to 4x that
value (about the raw ratio of 1) over the first half of the steps. Logged every eval: effective rank and the held-out L_pred (fixed validation views).
  AdamW, lr 3e-5 (hard cap 1e-4), cosine schedule with 5% warmup, gradient clipping 1.0, bf16 autocast on GPU.
Stability guard: after every --eval-every steps the effective rank exp(H(s^2 / sum s^2)) of the centred embeddings of held-out windows (subject-disjoint, all channels, the full 8 s) is computed; the run ABORTS if it falls more than 25% below the
pretrained encoder's rank, and the last good checkpoint is kept.

Subcommands:  windows  (raw CinC 2018 + Sleep-EDF night 1 -> unlabeled 8 s window arrays; no labels are read)   train   (the adaptation)   rank  (effective rank of an encoder, for the baseline)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS, WIN, SPAN = 200, 1600, 1200
CBRAMOD_ID = "braindecode/cbramod-pretrained"
CBRAMOD_REV = "20102c9bf86fe1112e9d0542b33315bd0c5bbc94"
LR_CAP = 1e-4
CINC_EEG = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1"]


# ---- data: unlabeled windows --------------------------------------------------------------------------------------------------------------------------------------

def cmd_windows(a) -> None:
    import mne
    import scipy.io as sio

    a.out.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in (a.cinc_raw / "cinc_first50.txt").read_text().split() if x.strip()]
    wins, subj = [], []
    for rid in ids:
        rec = a.cinc_raw / "training" / rid / rid
        hdr = Path(str(rec) + ".hea").read_text().splitlines()
        names = [l.split()[-1] for l in hdr[1:] if l.strip()]
        sig = sio.loadmat(str(rec) + ".mat")["val"][[names.index(c) for c in CINC_EEG]].astype(np.float64)  # microvolts (gain 1/uV)
        if (sig.std(axis=1) <= 1e-3).any():
            print(f"[skip] {rid}: a constant channel", flush=True); continue
        raw = mne.io.RawArray(sig * 1e-6, mne.create_info(CINC_EEG, FS, "eeg"), verbose="ERROR")
        raw.filter(0.3, 35.0, fir_design="firwin", verbose="ERROR")
        x = raw.get_data() * 1e6 / 100.0
        n = x.shape[1] // WIN
        w = x[:, : n * WIN].reshape(6, n, WIN).transpose(1, 0, 2)
        w = w[(w.std(axis=2) > 1e-7).all(axis=1)]
        wins.append(w.astype(np.float16)); subj += [rid] * len(w)
        print(f"[cinc] {rid}: {len(w)} windows", flush=True)
    np.save(a.out / "cinc_windows.npy", np.concatenate(wins)); np.save(a.out / "cinc_subjects.npy", np.array(subj))
    if a.sleep:
        from mne.datasets.sleep_physionet.age import fetch_data

        sw, ss = [], []
        for sid in range(83):
            try:
                files = fetch_data(subjects=[sid], recording=[1], on_missing="ignore")
            except Exception:
                continue
            if not files:
                continue
            raw = mne.io.read_raw_edf(files[0][0], preload=False, verbose="ERROR")  # night 1 only; the hypnogram is never opened
            picks = [c for c in raw.ch_names if c.upper().startswith("EEG")]
            raw.pick(picks).load_data(verbose="ERROR"); raw.filter(0.3, 35.0, fir_design="firwin", verbose="ERROR"); raw.resample(FS, verbose="ERROR")
            x = raw.get_data() * 1e6 / 100.0; n = x.shape[1] // WIN
            w = x[:, : n * WIN].reshape(len(picks), n, WIN).transpose(1, 0, 2); w = w[(w.std(axis=2) > 1e-7).all(axis=1)]
            if w.shape[1] == 2:
                sw.append(w.astype(np.float16)); ss += [f"sleep{sid}"] * len(w); print(f"[sleep] {sid}: {len(w)} windows", flush=True)
        np.save(a.out / "sleep_windows.npy", np.concatenate(sw)); np.save(a.out / "sleep_subjects.npy", np.array(ss))


# ---- model --------------------------------------------------------------------------------------------------------------------------------------------------------

def load_encoder(device: str, ckpt: Path | None = None) -> nn.Module:
    from braindecode.models import CBraMod

    if device.startswith("cuda"):
        torch.backends.cuda.enable_cudnn_sdp(False)  # the CBraMod CUDA workaround (see 01_extract_embeddings.py)
    m = CBraMod.from_pretrained(CBRAMOD_ID, revision=CBRAMOD_REV)
    if ckpt is not None:
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.to(device)


def feats(enc: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return enc(x, return_features=True)["features"].mean(dim=(1, 2))  # [B, C, patches, 200] -> [B, 200]


def bstd(z: torch.Tensor) -> torch.Tensor:
    """Per-batch standardization (zero mean, unit spread per dimension), no learned parameters. Fixed pretrained constants made the loss explode: the pretrained mean is 2 to 12 spreads wide, so any small drift of the encoder moved the features by tens of spreads and the lagging EMA target could not be tracked."""
    return (z - z.mean(0, keepdim=True)) / (z.std(0, keepdim=True) + 1e-6)


class Predictor(nn.Module):
    def __init__(self, d: int = 200) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


def effective_rank(z: np.ndarray) -> float:
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z.astype(np.float64), compute_uv=False) ** 2
    p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


@torch.no_grad()
def embed_windows(enc: nn.Module, w: np.ndarray, device: str, bs: int = 256) -> np.ndarray:
    enc.eval(); out = []
    for i in range(0, len(w), bs):
        x = torch.tensor(w[i:i + bs].astype(np.float32), device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out.append(feats(enc, x).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def heldout_pred_loss(online, target, g, val_w, dev, seed=123, bs=128):
    """L_pred on fixed validation views (fixed channel split and spans, held-out subjects), no gradient"""
    r = np.random.default_rng(seed); online.eval(); tot, n = 0.0, 0
    for i in range(0, len(val_w), bs):
        x = torch.tensor(val_w[i:i + bs].astype(np.float32), device=dev); B, C = x.shape[0], x.shape[1]
        perm = r.permutation(C); ca, cb = perm[: C // 2].tolist(), perm[C // 2:].tolist(); ta, tb = r.integers(0, WIN - SPAN + 1, B), r.integers(0, WIN - SPAN + 1, B)
        va = torch.stack([x[j, ca, ta[j]:ta[j] + SPAN] for j in range(B)]); vb = torch.stack([x[j, cb, tb[j]:tb[j] + SPAN] for j in range(B)])
        ua, ub, uta, utb = [bstd(feats(m, v).float()) for m, v in ((online, va), (online, vb), (target, va), (target, vb))]
        tot += float(F.mse_loss(g(ua), utb) + F.mse_loss(g(ub), uta)) * B; n += B
    return tot / max(n, 1)


def vicreg(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    u = u.float(); std = torch.sqrt(u.var(dim=0) + 1e-4)
    var = F.relu(1.0 - std).mean()
    uc = u - u.mean(0, keepdim=True); cov = (uc.T @ uc) / max(len(u) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / u.shape[1]


def cmd_rank(a) -> None:
    w = np.load(a.windows / "cinc_windows.npy", mmap_mode="r"); subj = np.load(a.windows / "cinc_subjects.npy")
    val_ids = sorted(set(subj))[-a.val_subjects:]; idx = np.where(np.isin(subj, val_ids))[0][:: a.val_stride]
    enc = load_encoder(a.device, a.ckpt)
    z = embed_windows(enc, np.asarray(w[idx]), a.device); print(json.dumps({"effective_rank": effective_rank(z), "n_val_windows": int(len(idx))}))


def cmd_train(a) -> None:
    if a.lr > LR_CAP:
        raise SystemExit(f"lr {a.lr} is above the hard cap {LR_CAP}")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = a.device
    a.out.mkdir(parents=True, exist_ok=True)
    cinc = np.load(a.windows / "cinc_windows.npy", mmap_mode="r"); subj = np.load(a.windows / "cinc_subjects.npy")
    val_ids = sorted(set(subj))[-a.val_subjects:]; is_val = np.isin(subj, val_ids)
    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0][:: a.val_stride]
    sleep = np.load(a.windows / "sleep_windows.npy", mmap_mode="r") if (a.windows / "sleep_windows.npy").exists() and a.sleep_every else None
    val_w = np.asarray(cinc[va_idx])
    online = load_encoder(dev); target = copy.deepcopy(online).eval()
    for p in target.parameters():
        p.requires_grad_(False)
    z0 = embed_windows(online, val_w, dev); rank0 = effective_rank(z0)
    g = Predictor().to(dev)
    params = list(online.parameters()) + list(g.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    warm = max(1, int(0.05 * a.steps))
    log = {"args": {k: str(v) for k, v in vars(a).items()}, "rank0": rank0, "steps": []}
    print(f"pretrained effective rank {rank0:.2f} on {len(va_idx)} held-out windows ({len(val_ids)} held-out subjects)", flush=True)
    t0, aborted = time.time(), None
    for step in range(1, a.steps + 1):
        lr = a.lr * (step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
        for gr in opt.param_groups:
            gr["lr"] = lr
        m = 0.9995 - (0.9995 - 0.996) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        use_sleep = sleep is not None and step % a.sleep_every == 0
        if use_sleep:
            x = torch.tensor(np.asarray(sleep[np.sort(rng.choice(len(sleep), a.batch, replace=False))]).astype(np.float32), device=dev)
        else:
            x = torch.tensor(np.asarray(cinc[np.sort(rng.choice(tr_idx, a.batch, replace=False))]).astype(np.float32), device=dev)
        C = x.shape[1]; perm = torch.randperm(C).tolist(); ca, cb = perm[: C // 2], perm[C // 2:]
        ta, tb = rng.integers(0, WIN - SPAN + 1, a.batch), rng.integers(0, WIN - SPAN + 1, a.batch)
        va = torch.stack([x[i, ca, ta[i]:ta[i] + SPAN] for i in range(a.batch)]); vb = torch.stack([x[i, cb, tb[i]:tb[i] + SPAN] for i in range(a.batch)])
        online.train()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            za, zb = feats(online, va).float(), feats(online, vb).float()
            with torch.no_grad():
                zta, ztb = feats(target, va).float(), feats(target, vb).float()
        ua, ub, uta, utb = bstd(za), bstd(zb), bstd(zta), bstd(ztb)
        l_pred = F.mse_loss(g(ua), utb) + F.mse_loss(g(ub), uta)
        var_a, cov_a = vicreg(ua); var_b, cov_b = vicreg(ub)
        l_var, l_cov = 0.5 * (var_a + var_b), 0.5 * (cov_a + cov_b)
        l_reg = l_var + l_cov
        if step == 1:
            lam0 = float(0.25 * l_pred.detach() / l_reg.detach().clamp_min(1e-8)); log["lambda0"] = lam0
        lam = lam0 * (1.0 + 3.0 * min(1.0, step / max(1.0, a.lam_ramp_frac * a.steps)))
        loss = l_pred + lam * l_reg
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
        with torch.no_grad():
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)
        if step % a.log_every == 0 or step == 1:
            rec = {"step": step, "loss": float(loss.detach()), "pred": float(l_pred.detach()), "var": float(l_var.detach()), "cov": float(l_cov.detach()), "lambda": lam, "reg_over_pred": float((lam * l_reg.detach()) / l_pred.detach()), "grad_norm": gn, "lr": lr, "sleep_batch": bool(use_sleep), "sec": round(time.time() - t0, 1)}
            if not np.isfinite(rec["loss"]):
                aborted = f"non-finite loss at step {step}"; log["steps"].append(rec); break
            log["steps"].append(rec); print(json.dumps(rec), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            rank = effective_rank(embed_windows(online, val_w, dev)); hp = heldout_pred_loss(online, target, g, val_w, dev); log.setdefault("ranks", []).append({"step": step, "effective_rank": rank, "heldout_l_pred": hp}); print(f"step {step}: effective rank {rank:.2f} (pretrained {rank0:.2f}), held-out L_pred {hp:.4f}", flush=True)
            if hp > 10.0:  # features are batch-standardized: 4.0 is the loss of a predictor that knows nothing, so more than 10 means the online and target encoders have come apart
                aborted = f"held-out L_pred {hp:.2f} at step {step} is above 10 (a no-information predictor scores about 4): the run has diverged"; break
            if rank < 0.75 * rank0:
                aborted = f"effective rank {rank:.2f} fell more than 25% below the pretrained {rank0:.2f} at step {step}"; break
            torch.save({k: v.cpu() for k, v in online.state_dict().items()}, a.out / "encoder_last_good.pt"); log["last_good_step"] = step
    log["aborted"] = aborted; log["wall_sec"] = round(time.time() - t0, 1)
    if aborted is None:
        torch.save({k: v.cpu() for k, v in online.state_dict().items()}, a.out / "encoder.pt")
    (a.out / "train_log.json").write_text(json.dumps(log, indent=1)); print("ABORTED: " + aborted if aborted else "done: encoder.pt written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows"); w.add_argument("--cinc-raw", type=Path, required=True); w.add_argument("--out", type=Path, required=True); w.add_argument("--sleep", action="store_true")
    for name in ("train", "rank"):
        p = sub.add_parser(name); p.add_argument("--windows", type=Path, required=True); p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--val-subjects", type=int, default=5); p.add_argument("--val-stride", type=int, default=8)
        if name == "rank":
            p.add_argument("--ckpt", type=Path, default=None)
        else:
            p.add_argument("--out", type=Path, required=True); p.add_argument("--steps", type=int, default=3000); p.add_argument("--batch", type=int, default=128); p.add_argument("--lr", type=float, default=3e-5)
            p.add_argument("--seed", type=int, default=0); p.add_argument("--eval-every", type=int, default=250); p.add_argument("--lam-ramp-frac", type=float, default=0.5, help="fraction of the steps over which lambda ramps from its calibrated start (0.25 x L_pred / L_reg) to 4x that"); p.add_argument("--log-every", type=int, default=50); p.add_argument("--sleep-every", type=int, default=0, help="every n-th batch comes from Sleep-EDF night 1 (0 = never; Stage 4a trains on CinC 2018 only)")
    a = ap.parse_args()
    {"windows": cmd_windows, "train": cmd_train, "rank": cmd_rank}[a.cmd](a)


if __name__ == "__main__":
    main()
