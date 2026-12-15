#!/usr/bin/env python3
"""Representation health of three encoders on the seizure cohorts (plan section 2.3 item 1). Zero scoring: only the cached h_last embeddings.
Windows: the same fixed random subsample (seed 0, at most 20000 windows pooled over all shards of a cohort; the shard/window order is identical across encoders, checked) for every encoder.
effective_rank_raw = exp(entropy of the normalised squared singular values of the centred h), float64 (same definition as 18b effective_rank); effective_rank_z = same after per-dimension z-scoring;
relative_spread = mean_d std(h_d) / (mean_d |mean(h_d)| + 1e-9) (same as the 18b parity check).
usage: python scripts/21a_v2_health.py --out health.json"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

D = Path.home() / "steadystate-data"
COH = {
    "CHB-MIT": {"pre": D / "embeddings/cbramod/chb-mit", "a4": D / "fa4_stage4a/embeddings/cbramod-lejepa4a/chb-mit", "v2": D / "lejepa_v2/emb/chb-mit"},
    "Siena": {"pre": D / "siena/emb/pre/siena", "a4": D / "siena/emb/a4/siena", "v2": D / "lejepa_v2/emb/siena"},
    "Helsinki": {"pre": D / "helsinki/emb/pre/cbramod/helsinki", "a4": D / "helsinki/emb/a4/cbramod/helsinki", "v2": D / "lejepa_v2/emb/helsinki"},
}


def erank(z):
    z = z.astype(np.float64); z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False) ** 2; p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--max-windows", type=int, default=20000); a = ap.parse_args(); out = {}
    for c, dirs in COH.items():
        H = {}; Y = {}
        for arm, d in dirs.items():
            fs = sorted(d.glob("*.npz")); H[arm] = [np.load(f)["h_last"].astype(np.float64) for f in fs]; Y[arm] = [np.load(f)["y"] for f in fs]; H[arm + "_ids"] = [f.stem for f in fs]
        for arm in ("a4", "v2"):
            assert H[arm + "_ids"] == H["pre_ids"] and all(len(x) == len(y) for x, y in zip(H[arm], H["pre"])), (c, arm)
        n = np.cumsum([0] + [len(x) for x in H["pre"]]); N = int(n[-1]); rng = np.random.default_rng(0); ix = np.sort(rng.choice(N, size=min(a.max_windows, N), replace=False))
        out[c] = {"n_windows_total": N, "n_subsample": int(len(ix)), "n_shards": len(H["pre"])}
        for arm in ("pre", "a4", "v2"):
            h = np.concatenate(H[arm])[ix]; z = (h - h.mean(0)) / (h.std(0) + 1e-9)
            out[c][arm] = {"finite": bool(np.isfinite(h).all()), "effective_rank_raw": erank(h), "effective_rank_z": erank(z), "relative_spread": float(h.std(0).mean() / (np.abs(h.mean(0)).mean() + 1e-9)), "mean_abs_h": float(np.abs(h).mean()), "mean_dim_std": float(h.std(0).mean())}
            print(c, arm, out[c][arm], flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
