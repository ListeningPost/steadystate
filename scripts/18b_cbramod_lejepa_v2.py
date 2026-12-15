#!/usr/bin/env python3
"""CBraMod-LeJEPA v2 (PLAN-steadystate-helsinki-and-lejepa-v2.md, Part 2): UNLABELED Good-View disjoint-channel LeJEPA adaptation of the 4.9M CBraMod, commercial-safe data only.

Data (labels never read; CHB-MIT, Siena, Helsinki and Sleep-EDF never touched):
  OpenNeuro ds004504 (CC0, 19-ch 10-20, 88 subjects) and ds003775 (CC0, 64-ch 10-10 -> the 19 standard electrodes, 111 subjects): the 18 longitudinal bipolar pairs of SIENA_PAIRS, split 9 v 9 into disjoint views
  PhysioNet CinC 2018 training (open access): 6 channels (F3-M2 F4-M1 C3-M2 C4-M1 O1-M2 O2-M1), split 3 v 3, up to 250 subjects, every --window-stride-th 8 s window kept (memory)
  10% of the subjects of EACH source are held out (never trained on) to monitor effective rank and the held-out prediction loss.
Changes from v1 (FA4a), each from the plan: (1) 18-channel views plus more subjects, (2) a separate 2-layer projector p: 200 -> 256 -> 200 so the prediction/whitening loss lives in z = p(h) and h (the downstream feature) is not distorted by the whitening,
(3) a zero-initialised residual predictor g(u) = u + MLP(u) (starts at the identity), (4) SIGReg: a sliced Epps-Pulley Gaussianity penalty (256 random unit directions, characteristic function matched to exp(-w^2/2) on a fixed grid) on the centred projector outputs, not on batch-standardised ones.
Per step an EMA target (encoder and projector, momentum 0.996 -> 0.9995 cosine) gives the targets; L = L_pred(z) + lambda * L_sigreg(z), lambda calibrated at step 1 so that lambda * L_sigreg = 0.25 * L_pred and ramped to 1.0 * L_pred over the first 10% of steps.
AdamW lr 3e-5 (cap 1e-4), cosine schedule, 5% warmup, grad-clip 1.0, bf16 autocast; the batch alternates 18-channel and 6-channel sources.
Guard every --eval-every steps on held-out windows (all channels, the full 8 s): raw effective rank of h on the 18-ch and the 6-ch windows, effective rank of the per-dimension standardised h, effective rank of z, and the held-out L_pred. HARD ABORT when the raw effective rank of h on either set falls
more than 25% below the pretrained CBraMod's on the SAME windows; the last healthy checkpoint is kept. After training a parity check loads the checkpoint and requires finite embeddings with relative spread > 1e-2 and raw effective rank >= the pretrained rank.

subcommands: prep (windows), train, rank
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

FS, WIN, SPAN = 200, 1600, 1200
CBRAMOD_ID = "braindecode/cbramod-pretrained"
CBRAMOD_REV = "20102c9bf86fe1112e9d0542b33315bd0c5bbc94"
LR_CAP = 1e-4
CINC_EEG = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1"]
SIENA_PAIRS = ("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ")
ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
NEED = sorted({x for p in SIENA_PAIRS for x in p.split("-")})


# ---- data ----------------------------------------------------------------------------------------------------------------------------------------------------------

def _windows(x: np.ndarray, stride: int = 1) -> np.ndarray:
    n = x.shape[1] // WIN
    w = x[:, : n * WIN].reshape(x.shape[0], n, WIN).transpose(1, 0, 2)
    w = w[(w.std(axis=2) > 1e-7).all(axis=1) & (np.abs(w).max(axis=(1, 2)) < 100.0)]  # a flat channel, or a sample beyond 10 mV (a corrupt segment), drops the window
    return w[::stride].astype(np.float16)


def _oneu_one(args):
    import mne

    path, sid = args
    try:
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR") if str(path).endswith(".set") else mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        canon = {}
        for ch in raw.ch_names:
            c = ch.upper().replace("EEG", "").replace("-REF", "").strip(" _-.")
            canon[ALIAS.get(c, c)] = ch
        miss = [x for x in NEED if x not in canon]
        if miss:
            return sid, None, f"missing {miss}"
        raw.pick([canon[x] for x in NEED]); sf = float(raw.info["sfreq"])
        X = raw.get_data(); ix = {x: i for i, x in enumerate(NEED)}
        if np.median(X.std(axis=1)) > 1e-2:  # more than 10 mV: the file stores microvolts under a volt label (ds003775's EDF headers do), so rescale to volts
            X = X * 1e-6
        bip = np.stack([X[ix[a]] - X[ix[b]] for a, b in (p.split("-") for p in SIENA_PAIRS)])
        r2 = mne.io.RawArray(bip, mne.create_info(list(SIENA_PAIRS), sf, "eeg"), verbose="ERROR")
        r2.filter(0.3, 35.0, fir_design="firwin", verbose="ERROR"); r2.resample(FS, verbose="ERROR")
        return sid, _windows(r2.get_data() * 1e6 / 100.0), ""
    except Exception as e:  # report, never silently drop
        return sid, None, repr(e)[:160]


def _cinc_one(args):
    import mne
    import scipy.io as sio

    rec, rid, stride = args
    try:
        hdr = Path(str(rec) + ".hea").read_text().splitlines(); names = [l.split()[-1] for l in hdr[1:] if l.strip()]
        sig = sio.loadmat(str(rec) + ".mat")["val"][[names.index(c) for c in CINC_EEG]].astype(np.float64)
        if (sig.std(axis=1) <= 1e-3).any():
            return rid, None, "constant channel"
        raw = mne.io.RawArray(sig * 1e-6, mne.create_info(CINC_EEG, FS, "eeg"), verbose="ERROR"); raw.filter(0.3, 35.0, fir_design="firwin", verbose="ERROR")
        return rid, _windows(raw.get_data() * 1e6 / 100.0, stride), ""
    except Exception as e:
        return rid, None, repr(e)[:160]


def cmd_prep(a) -> None:
    from multiprocessing import Pool

    a.out.mkdir(parents=True, exist_ok=True); log = {}
    jobs = []
    for sub in sorted(p.name for p in (a.ds004504 / "").glob("sub-*")):
        f = a.ds004504 / sub / "eeg" / f"{sub}_task-eyesclosed_eeg.set"
        if f.exists():
            jobs.append((str(f), f"ds004504:{sub}"))
    for sub in sorted(p.name for p in a.ds003775.glob("sub-*")):
        for f in sorted((a.ds003775 / sub).glob("ses-*/eeg/*_eeg.edf")):
            jobs.append((str(f), f"ds003775:{sub}"))
    ws, sj = [], []
    with Pool(a.jobs) as pool:
        for sid, w, why in pool.imap(_oneu_one, jobs):
            if w is None or not len(w):
                log[sid] = why or "no windows"; print(f"[openneuro] SKIP {sid}: {why}", flush=True); continue
            ws.append(w); sj += [sid] * len(w); print(f"[openneuro] {sid}: {len(w)} windows", flush=True)
    np.save(a.out / "oneu_windows.npy", np.concatenate(ws)); np.save(a.out / "oneu_subjects.npy", np.array(sj))
    ids = sorted({p.name for p in (a.cinc_raw / "training").iterdir() if p.is_dir()})[:: a.cinc_every][: a.cinc_n]
    cw, cs = [], []
    with Pool(a.jobs) as pool:
        for rid, w, why in pool.imap(_cinc_one, [(a.cinc_raw / "training" / r / r, r, a.window_stride) for r in ids]):
            if w is None or not len(w):
                log[rid] = why or "no windows"; print(f"[cinc] SKIP {rid}: {why}", flush=True); continue
            cw.append(w); cs += [rid] * len(w); print(f"[cinc] {rid}: {len(w)} windows", flush=True)
    np.save(a.out / "cinc_windows.npy", np.concatenate(cw)); np.save(a.out / "cinc_subjects.npy", np.array(cs))
    (a.out / "prep_log.json").write_text(json.dumps({"skipped": log, "n_cinc_subjects": len(set(cs)), "n_oneu_subjects": len(set(sj))}, indent=1))


# ---- model ---------------------------------------------------------------------------------------------------------------------------------------------------------
# torch is imported lazily so `prep` runs without it being initialised in the worker pool

def _t():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def load_encoder(device: str, ckpt: Path | None = None):
    torch, nn, F = _t()
    from braindecode.models import CBraMod

    if device.startswith("cuda"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    m = CBraMod.from_pretrained(CBRAMOD_ID, revision=CBRAMOD_REV)
    if ckpt is not None:
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.to(device)


def feats(enc, x):
    return enc(x, return_features=True)["features"].mean(dim=(1, 2))


def make_modules(device):
    torch, nn, F = _t()

    class Projector(nn.Module):
        def __init__(self, d=200, hdim=256):
            super().__init__(); self.net = nn.Sequential(nn.Linear(d, hdim), nn.LayerNorm(hdim), nn.GELU(), nn.Linear(hdim, d))

        def forward(self, h):
            return self.net(h)

    class ResPredictor(nn.Module):
        """g(u) = u + MLP(u); the last Linear starts at zero, so step 0 is exactly the identity"""
        def __init__(self, d=200):
            super().__init__(); self.net = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

        def forward(self, u):
            return u + self.net(u)

    return Projector().to(device), ResPredictor().to(device)


GRID = (0.2, 0.5, 1.0, 1.5, 2.0, 3.0)


def sigreg(z, n_dir: int = 256):
    """sliced Epps-Pulley Gaussianity penalty on centred z [B, D]: project on random unit directions, match the empirical characteristic function to exp(-w^2/2) at fixed frequencies, weighted by exp(-w^2/2)"""
    torch, nn, F = _t()
    z = z.float(); z = z - z.mean(0, keepdim=True)
    A = torch.randn(z.shape[1], n_dir, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    t = z @ A; loss = 0.0
    for w in GRID:
        re, im = torch.cos(w * t).mean(0), torch.sin(w * t).mean(0)
        loss = loss + math.exp(-0.5 * w * w) * ((re - math.exp(-0.5 * w * w)) ** 2 + im ** 2).mean()
    return loss * z.shape[0]


def effective_rank(z: np.ndarray) -> float:
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z.astype(np.float64), compute_uv=False) ** 2
    p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def embed_windows(enc, w: np.ndarray, device: str, bs: int = 256, proj=None):
    torch, nn, F = _t()
    enc.eval(); out, outz = [], []
    with torch.no_grad():
        for i in range(0, len(w), bs):
            x = torch.tensor(w[i:i + bs].astype(np.float32), device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                h = feats(enc, x).float()
                out.append(h.cpu().numpy())
                if proj is not None:
                    outz.append(proj(h).float().cpu().numpy())
    return (np.concatenate(out), np.concatenate(outz)) if proj is not None else np.concatenate(out)


def views(x, rng, device):
    torch, nn, F = _t()
    B, C = x.shape[0], x.shape[1]; perm = torch.randperm(C).tolist(); ca, cb = perm[: C // 2], perm[C // 2: 2 * (C // 2)]
    ta, tb = rng.integers(0, WIN - SPAN + 1, B), rng.integers(0, WIN - SPAN + 1, B)
    va = torch.stack([x[i, ca, ta[i]:ta[i] + SPAN] for i in range(B)]); vb = torch.stack([x[i, cb, tb[i]:tb[i] + SPAN] for i in range(B)])
    return va, vb


def split_subjects(subj: np.ndarray, frac: float = 0.10):
    """hold out the last 10% of the subjects of each source (the source is the prefix before ':' for OpenNeuro, 'cinc' otherwise), deterministic"""
    src = np.array([s.split(":")[0] if ":" in s else "cinc" for s in subj]); held = set()
    for s in sorted(set(src)):
        ids = sorted({x for x, y in zip(subj, src) if y == s}); k = max(1, int(round(frac * len(ids)))); held |= set(ids[-k:])
    return np.isin(subj, sorted(held))


def cmd_rank(a) -> None:
    out = {}
    for name in ("oneu", "cinc"):
        w = np.load(a.windows / f"{name}_windows.npy", mmap_mode="r"); subj = np.load(a.windows / f"{name}_subjects.npy"); hv = split_subjects(subj)
        idx = np.where(hv)[0][:: a.val_stride]; enc = load_encoder(a.device, a.ckpt); out[name] = effective_rank(embed_windows(enc, np.asarray(w[idx]), a.device))
    print(json.dumps(out))


def cmd_train(a) -> None:
    torch, nn, F = _t()
    if a.lr > LR_CAP:
        raise SystemExit(f"lr {a.lr} is above the hard cap {LR_CAP}")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = a.device; a.out.mkdir(parents=True, exist_ok=True)
    src = {}
    for name in ("oneu", "cinc"):
        w = np.load(a.windows / f"{name}_windows.npy", mmap_mode="r"); subj = np.load(a.windows / f"{name}_subjects.npy"); hv = split_subjects(subj)
        src[name] = {"w": w, "tr": np.where(~hv)[0], "va": np.where(hv)[0][:: a.val_stride]}
        print(f"{name}: {len(src[name]['tr'])} train windows ({len(set(subj[~hv]))} subjects), {len(src[name]['va'])} held-out windows ({len(set(subj[hv]))} subjects)", flush=True)
    val = {n: np.asarray(s["w"][s["va"]]) for n, s in src.items()}
    online = load_encoder(dev); target = copy.deepcopy(online).eval(); proj, g = make_modules(dev)
    with torch.no_grad():  # scale-only init of the projector's last layer so z starts at unit per-dim std: SIGReg's gradient vanishes when z is tiny (first attempt: z std 0.11, SIGReg flat, rank collapsed). Uses training windows only.
        xs = torch.tensor(np.asarray(src["cinc"]["w"][np.sort(rng.choice(src["cinc"]["tr"], 256, replace=False))]).astype(np.float32), device=dev)
        zs = proj(feats(online.eval(), xs).float()); sc = float(zs.std(0).mean()); proj.net[-1].weight.mul_(1.0 / sc); proj.net[-1].bias.mul_(1.0 / sc); print(f"projector scale calibration: z std {sc:.4f} -> 1.0", flush=True)
    proj_t = copy.deepcopy(proj).eval()
    for p in list(target.parameters()) + list(proj_t.parameters()):
        p.requires_grad_(False)
    rank0 = {n: effective_rank(embed_windows(online, val[n], dev)) for n in val}
    params = list(online.parameters()) + list(proj.parameters()) + list(g.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01); warm = max(1, int(0.05 * a.steps))
    log = {"args": {k: str(v) for k, v in vars(a).items()}, "rank0": rank0, "steps": [], "ranks": []}
    print("pretrained effective rank on held-out windows:", {k: round(v, 2) for k, v in rank0.items()}, flush=True)
    t0, aborted, lam0 = time.time(), None, None
    for step in range(1, a.steps + 1):
        lr = a.lr * (step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
        for gr in opt.param_groups:
            gr["lr"] = lr
        m = 0.9995 - (0.9995 - 0.996) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        name = "oneu" if step % 2 == 1 else "cinc"; S = src[name]
        x = torch.tensor(np.asarray(S["w"][np.sort(rng.choice(S["tr"], a.batch, replace=False))]).astype(np.float32), device=dev)
        va, vb = views(x, rng, dev); online.train(); proj.train(); g.train()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            ha, hb = feats(online, va).float(), feats(online, vb).float()
            with torch.no_grad():
                hta, htb = feats(target, va).float(), feats(target, vb).float()
        za, zb = proj(ha), proj(hb)
        with torch.no_grad():
            zta, ztb = proj_t(hta), proj_t(htb)
        l_pred = F.mse_loss(g(za), ztb) + F.mse_loss(g(zb), zta)
        l_sig = 0.5 * (sigreg(za) + sigreg(zb))
        if lam0 is None:
            lam0 = float(0.25 * l_pred.detach() / l_sig.detach().clamp_min(1e-8)); log["lambda0"] = lam0
        lam = lam0 * (1.0 + 3.0 * min(1.0, step / max(1.0, 0.10 * a.steps)))
        loss = l_pred + lam * l_sig
        opt.zero_grad(set_to_none=True); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)); opt.step()
        with torch.no_grad():
            for po, pt in zip(list(online.parameters()) + list(proj.parameters()), list(target.parameters()) + list(proj_t.parameters())):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)
        if step % a.log_every == 0 or step == 1:
            rec = {"step": step, "src": name, "loss": float(loss.detach()), "pred": float(l_pred.detach()), "sigreg": float(l_sig.detach()), "lambda": lam, "reg_over_pred": float(lam * l_sig.detach() / l_pred.detach()), "grad_norm": gn, "lr": lr}
            if not np.isfinite(rec["loss"]):
                aborted = f"non-finite loss at step {step}"; log["steps"].append(rec); break
            log["steps"].append(rec); print(json.dumps(rec), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = {"step": step}; hp = []
            for n in val:
                h, z = embed_windows(online, val[n], dev, proj=proj)
                r[f"rank_h_{n}"] = effective_rank(h); r[f"rank_hstd_{n}"] = effective_rank((h - h.mean(0)) / (h.std(0) + 1e-6)); r[f"rank_z_{n}"] = effective_rank(z)
            r["heldout_l_pred"] = heldout = float(np.mean(heldout_pred(online, target, proj, proj_t, g, val, dev)))
            log["ranks"].append(r); print(json.dumps(r), flush=True)
            bad = [n for n in val if r[f"rank_h_{n}"] < 0.75 * rank0[n]]
            if bad:
                aborted = f"raw effective rank of h on held-out {bad} fell more than 25% below the pretrained {({n: round(rank0[n], 2) for n in bad})} at step {step}"; break
            if not np.isfinite(heldout) or heldout > 50.0:
                aborted = f"held-out L_pred {heldout} at step {step}: diverged"; break
            torch.save({k: v.cpu() for k, v in online.state_dict().items()}, a.out / "encoder_last_good.pt"); log["last_good_step"] = step
    log["aborted"] = aborted; log["wall_sec"] = round(time.time() - t0, 1)
    ck = a.out / ("encoder.pt" if aborted is None else "encoder_last_good.pt")
    if aborted is None:
        torch.save({k: v.cpu() for k, v in online.state_dict().items()}, ck)
    if ck.exists():  # parity check of the checkpoint that would be evaluated
        enc = load_encoder(dev, ck); par = {}
        for n in val:
            h = embed_windows(enc, val[n], dev); par[n] = {"finite": bool(np.isfinite(h).all()), "relative_spread": float(h.std(0).mean() / (np.abs(h.mean(0)).mean() + 1e-9)), "rank_h": effective_rank(h), "rank0": rank0[n], "ok": bool(np.isfinite(h).all() and h.std(0).mean() / (np.abs(h.mean(0)).mean() + 1e-9) > 1e-2 and effective_rank(h) >= rank0[n])}
        log["parity"] = par; print("parity:", json.dumps(par), flush=True)
    (a.out / "train_log.json").write_text(json.dumps(log, indent=1)); print("ABORTED: " + aborted if aborted else "done: encoder.pt written", flush=True)


def heldout_pred(online, target, proj, proj_t, g, val, dev, seed=123, bs=128):
    torch, nn, F = _t()
    r = np.random.default_rng(seed); online.eval(); proj.eval(); g.eval(); out = []
    with torch.no_grad():
        for n, w in val.items():
            tot, k = 0.0, 0
            for i in range(0, len(w), bs):
                x = torch.tensor(w[i:i + bs].astype(np.float32), device=dev); va, vb = views(x, r, dev)
                za, zb = proj(feats(online, va).float()), proj(feats(online, vb).float()); zta, ztb = proj_t(feats(target, va).float()), proj_t(feats(target, vb).float())
                tot += float(F.mse_loss(g(za), ztb) + F.mse_loss(g(zb), zta)) * len(x); k += len(x)
            out.append(tot / max(k, 1))
    return out


def bstd(h, eps: float = 1e-4):
    return (h - h.mean(0, keepdim=True)) / (h.std(0, keepdim=True) + eps)


def heldout_pred21(online, target, g, val, dev, seed=123, bs=128):
    torch, nn, F = _t()
    r = np.random.default_rng(seed); online.eval(); g.eval(); out = []
    with torch.no_grad():
        for n, w in val.items():
            tot, k = 0.0, 0
            for i in range(0, len(w) - bs + 1, bs):
                x = torch.tensor(w[i:i + bs].astype(np.float32), device=dev); va, vb = views(x, r, dev)
                ha, hb = feats(online, va).float(), feats(online, vb).float(); hta, htb = feats(target, va).float(), feats(target, vb).float()
                tot += float(F.mse_loss(g(bstd(ha)), bstd(htb)) + F.mse_loss(g(bstd(hb)), bstd(hta))) * bs; k += bs
            out.append(tot / max(k, 1))
    return out


def cmd_train21(a) -> None:
    """v2.1: no projector; L_pred and SIGReg both live on bstd(h); 200-step frozen-encoder predictor warmup; full-strength SIGReg (lambda*L_sig = L_pred) calibrated at unfreeze; optional frozen-pretrained geometry tether (v2.2)"""
    torch, nn, F = _t()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = a.device; a.out.mkdir(parents=True, exist_ok=True)
    src = {}
    for name in ("oneu", "cinc"):
        w = np.load(a.windows / f"{name}_windows.npy", mmap_mode="r"); subj = np.load(a.windows / f"{name}_subjects.npy"); hv = split_subjects(subj)
        src[name] = {"w": w, "tr": np.where(~hv)[0], "va": np.where(hv)[0][:: a.val_stride]}
        print(f"{name}: {len(src[name]['tr'])} train windows, {len(src[name]['va'])} held-out windows", flush=True)
    val = {n: np.asarray(s["w"][s["va"]]) for n, s in src.items()}
    online = load_encoder(dev); target = copy.deepcopy(online).eval(); _, g = make_modules(dev)
    pre = copy.deepcopy(online).eval() if a.tether > 0 else None
    for mdl in (target, pre):
        if mdl is not None:
            for p_ in mdl.parameters():
                p_.requires_grad_(False)
    rank0 = {n: effective_rank(embed_windows(online, val[n], dev)) for n in val}
    print("pretrained effective rank on held-out windows:", {k: round(v, 2) for k, v in rank0.items()}, flush=True)
    log = {"variant": "v2.3" if a.ramp else ("v2.2" if a.tether > 0 else "v2.1"), "args": {k: str(v) for k, v in vars(a).items()}, "rank0": rank0, "steps": [], "ranks": []}
    for p_ in online.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(g.parameters(), lr=a.pred_lr, weight_decay=0.01)
    t0, aborted, lam, last, lam_base = time.time(), None, None, a.steps - a.warmup, None
    for step in range(1, a.steps + 1):
        if step == a.warmup + 1:  # unfreeze the encoder
            for p_ in online.parameters():
                p_.requires_grad_(True)
            opt = torch.optim.AdamW([{"params": online.parameters(), "lr": a.lr}, {"params": g.parameters(), "lr": a.pred_lr}], weight_decay=0.01)
            enc_params = list(online.parameters()) + list(g.parameters())
        if step > a.warmup:
            f = 0.5 * (1 + math.cos(math.pi * (step - a.warmup - 1) / max(1, last))); opt.param_groups[0]["lr"] = a.lr * f; opt.param_groups[1]["lr"] = a.pred_lr * f
            m = 0.9995 - (0.9995 - 0.996) * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, last)))
        name = "oneu" if step % 2 == 1 else "cinc"; S = src[name]
        x = torch.tensor(np.asarray(S["w"][np.sort(rng.choice(S["tr"], a.batch, replace=False))]).astype(np.float32), device=dev)
        va, vb = views(x, rng, dev); online.eval() if step <= a.warmup else online.train(); g.train()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            with torch.set_grad_enabled(step > a.warmup):
                ha, hb = feats(online, va).float(), feats(online, vb).float()
            with torch.no_grad():
                hta, htb = feats(target, va).float(), feats(target, vb).float()
                if pre is not None:
                    hpa, hpb = feats(pre, va).float(), feats(pre, vb).float()
        za, zb = bstd(ha), bstd(hb)
        with torch.no_grad():
            tta, ttb = bstd(hta), bstd(htb)
        l_pred = F.mse_loss(g(za), ttb) + F.mse_loss(g(zb), tta)
        l_sig = 0.5 * (sigreg(za) + sigreg(zb))
        if step == a.warmup + 1:
            lam = float((0.25 if a.ramp else 1.0) * l_pred.detach() / l_sig.detach().clamp_min(1e-8)); log["lambda"] = lam; lam_base = lam
        if a.ramp and step > a.warmup:  # v2.3: fast ramp 0.25x -> 1.0x over the first 10% of steps
            lam = lam_base * (1.0 + 3.0 * min(1.0, (step - a.warmup) / max(1.0, 0.10 * a.steps)))
        loss = l_pred + (lam * l_sig if lam is not None else 0.0 * l_sig)
        l_teth = None
        if pre is not None and step > a.warmup:
            l_teth = F.mse_loss(za, bstd(hpa)) + F.mse_loss(zb, bstd(hpb)); loss = loss + a.tether * l_teth
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(g.parameters()) + (list(online.parameters()) if step > a.warmup else []), 1.0)); opt.step()
        if step > a.warmup:
            with torch.no_grad():
                for po, pt in zip(online.parameters(), target.parameters()):
                    pt.mul_(m).add_(po.detach(), alpha=1 - m)
        else:
            target.load_state_dict(online.state_dict())
        if step % a.log_every == 0 or step in (1, a.warmup + 1):
            rec = {"step": step, "src": name, "loss": float(loss.detach()), "pred": float(l_pred.detach()), "sigreg": float(l_sig.detach()), "lambda": lam, "tether": None if l_teth is None else float(l_teth.detach()), "grad_norm": gn, "lr": opt.param_groups[0]["lr"]}
            if not np.isfinite(rec["loss"]):
                aborted = f"non-finite loss at step {step}"; log["steps"].append(rec); break
            log["steps"].append(rec); print(json.dumps(rec), flush=True)
        if step % a.eval_every == 0 or step == a.steps or step == a.warmup:
            r = {"step": step}
            for n in val:
                h = embed_windows(online, val[n], dev); r[f"rank_h_{n}"] = effective_rank(h); r[f"rank_hstd_{n}"] = effective_rank((h - h.mean(0)) / (h.std(0) + 1e-6))
            r["heldout_l_pred"] = heldout = float(np.mean(heldout_pred21(online, target, g, val, dev)))
            log["ranks"].append(r); print(json.dumps(r), flush=True)
            bad = [n for n in val if r[f"rank_h_{n}"] < 0.75 * rank0[n]]
            if bad:
                aborted = f"raw effective rank of h on held-out {bad} fell more than 25% below the pretrained {({n: round(rank0[n], 2) for n in bad})} at step {step}"; break
            if not np.isfinite(heldout) or heldout > 50.0:
                aborted = f"held-out L_pred {heldout} at step {step}: diverged"; break
            torch.save({k: v.cpu() for k, v in online.state_dict().items()}, a.out / "encoder_last_good.pt"); log["last_good_step"] = step
            if a.stop_at and step >= a.stop_at:
                log["screen_stopped_at"] = step; break
    log["aborted"] = aborted; log["wall_sec"] = round(time.time() - t0, 1)
    ck = a.out / ("encoder.pt" if aborted is None and not a.stop_at else "encoder_last_good.pt")
    if aborted is None and not a.stop_at:
        torch.save({k: v.cpu() for k, v in online.state_dict().items()}, ck)
    if ck.exists():
        enc = load_encoder(dev, ck); par = {}
        for n in val:
            h = embed_windows(enc, val[n], dev); sp = float(h.std(0).mean() / (np.abs(h.mean(0)).mean() + 1e-9))
            par[n] = {"finite": bool(np.isfinite(h).all()), "relative_spread": sp, "rank_h": effective_rank(h), "rank0": rank0[n], "ok": bool(np.isfinite(h).all() and sp > 1e-2 and effective_rank(h) >= rank0[n])}
        log["parity"] = par; print("parity:", json.dumps(par), flush=True)
    (a.out / "train_log.json").write_text(json.dumps(log, indent=1)); print("ABORTED: " + aborted if aborted else "done: encoder.pt written", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--ds004504", type=Path, required=True); p.add_argument("--ds003775", type=Path, required=True); p.add_argument("--cinc-raw", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cinc-every", type=int, default=4); p.add_argument("--cinc-n", type=int, default=250); p.add_argument("--window-stride", type=int, default=4); p.add_argument("--jobs", type=int, default=6)
    for name in ("train", "train21", "rank"):
        q = sub.add_parser(name); q.add_argument("--windows", type=Path, required=True); q.add_argument("--device", default="cuda"); q.add_argument("--val-stride", type=int, default=4)
        if name == "rank":
            q.add_argument("--ckpt", type=Path, default=None)
        else:
            q.add_argument("--out", type=Path, required=True); q.add_argument("--steps", type=int, default=3000); q.add_argument("--batch", type=int, default=64); q.add_argument("--lr", type=float, default=3e-5)
            q.add_argument("--warmup", type=int, default=200); q.add_argument("--pred-lr", type=float, default=3e-4); q.add_argument("--tether", type=float, default=0.0); q.add_argument("--ramp", action="store_true"); q.add_argument("--stop-at", type=int, default=0)
            q.add_argument("--seed", type=int, default=0); q.add_argument("--eval-every", type=int, default=250); q.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args(); {"prep": cmd_prep, "train": cmd_train, "train21": cmd_train21, "rank": cmd_rank}[a.cmd](a)


if __name__ == "__main__":
    main()
