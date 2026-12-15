#!/usr/bin/env python3
"""Re-run the Track A (CinC 2015) cross-validation for the Space: same code, folds, splits and seeds as scripts/19b_icu2015_eval.py, with alpha 0.10 added, and save only what the Space needs.

19b is imported from its file (read-only); this script changes none of its logic, only the list of alpha values, and skips its bootstrap tables. What is stored is derived: per-record out-of-fold probabilities, the
Mondrian-M4 and predictive-entropy suppression decisions per (feature set, base head, alpha), the number of certify-slice true alarms per fold and alarm type, and the fold count with no finite-sample guarantee.
No waveform, no feature matrix. The saved 19b out-of-fold probabilities are checked for equality, so a drift in the library or the data stops the run.
usage: python scripts/09f_regen_icu_space.py --eval-script <path to 19b_icu2015_eval.py> --data-dir ~/steadystate-data/icu2015 --out <scratch>/icu_space_pack.npz"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

ALPHAS = (0.01, 0.02, 0.05, 0.10)
RULES = ("mondrian", "entropy_empirical")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-script", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("icu_eval", a.eval_script)
    ev = importlib.util.module_from_spec(spec); sys.modules["icu_eval"] = ev; spec.loader.exec_module(ev)  # type: ignore[union-attr]
    D = a.data_dir
    recs = json.loads((D / "inventory.json").read_text())["records"]; N = len(recs)
    y = np.array([r["label"] for r in recs]); typ = np.array([ev.TYPES.index(r["type"]) for r in recs]); strata = typ * 2 + y
    raw = {"h_sqi": np.load(D / "h_sqi_raw.npy"), "h_moment": np.load(D / "h_moment_raw.npy")}
    onehot = np.eye(len(ev.TYPES))[typ]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ev.SEED).split(np.zeros(N), strata))
    P = {fs: {m: np.full(N, np.nan) for m in ev.METHODS} for fs in ev.FSETS}
    TAU = {fs: {m: np.full(N, np.nan) for m in ev.METHODS} for fs in ev.FSETS}
    SUP: dict[tuple, np.ndarray] = {}
    LV: dict[tuple, int] = {}
    cert_true = np.zeros((5, len(ev.TYPES)), int); cert_n = np.zeros((5, len(ev.TYPES)), int)
    t0 = time.time()
    for fo, (tr, te) in enumerate(folds):
        H = ev.build(raw, tr)
        r = ev.run_fold(fo, tr, te, H, y, typ, strata, onehot, lambda s: print(s, flush=True))
        for t in range(len(ev.TYPES)):
            cert_true[fo, t] = int(y[r["cer"]][typ[r["cer"]] == t].sum()); cert_n[fo, t] = int((typ[r["cer"]] == t).sum())
        for fs in ev.FSETS:
            for m in ev.METHODS:
                p = r["res"][fs]["P"][m]
                P[fs][m][te] = p["te"]; TAU[fs][m][te] = ev.pick_tau(y[r["sel"]], p["sel"])
                for al in ALPHAS:
                    rules = ev.m4_rules(p["te"], p["sel"], y[r["sel"]], p["cer"], y[r["cer"]], al)
                    LV[(fs, m, al)] = LV.get((fs, m, al), 0) + int(bool(rules.pop("_mondrian_level_gt1")))
                    for rule in RULES:
                        SUP.setdefault((fs, m, al, rule), np.zeros(N, bool))[te] = rules[rule]
        print(f"fold {fo} done {time.time() - t0:.0f}s", flush=True)
    saved = np.load(D / "results" / "oof_predictions.npz")
    for fs in ev.FSETS:
        for m in ev.METHODS:
            assert np.allclose(P[fs][m], saved[f"p_{fs}_{m}"], atol=1e-9), f"probabilities differ from the saved 19b run: {fs} {m}"
            assert np.allclose(TAU[fs][m], saved[f"tau_{fs}_{m}"]), f"tau differs: {fs} {m}"
    print("OK: re-run probabilities and thresholds equal the saved 19b out-of-fold outputs", flush=True)
    out: dict[str, np.ndarray] = {"y": y.astype(np.uint8), "typ": typ.astype(np.uint8), "cert_true": cert_true, "cert_n": cert_n, "alphas": np.array(ALPHAS), "types": np.array(ev.TYPES), "fsets": np.array(ev.FSETS), "methods": np.array(ev.METHODS)}
    for fs in ev.FSETS:
        for m in ev.METHODS:
            out[f"p_{fs}_{m}"] = P[fs][m].astype(np.float16); out[f"tau_{fs}_{m}"] = TAU[fs][m].astype(np.float16)
            for al in ALPHAS:
                out[f"lv_{fs}_{m}_{int(round(al * 100))}"] = np.array(LV[(fs, m, al)], np.uint8)
                for rule in RULES:
                    out[f"sup_{fs}_{m}_{int(round(al * 100))}_{rule}"] = np.packbits(SUP[(fs, m, al, rule)])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
