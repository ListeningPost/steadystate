#!/usr/bin/env python3
"""Pack held-out CinC 2018 epochs for the Space (Tab 3). Same protocol as `scripts/10_cinc2018_bridge.py eval` (5-fold subject CV, ridge bridge with k = 50 pairs, 5 random draws of the pairs, conformal alpha_target on the 5-stage head,
the first 20% of each held-out subject's epochs calibrate the controller and the rest is the stream), with two additions: the online conformal controller is run for a grid of alpha values, and per-epoch outputs are kept.

Written to --out: per-epoch derived outputs for ~200 held-out stream epochs chosen by seeded proportional stratification over (true stage x abstained at alpha 0.05): head probabilities (float16), the top-5 HypothesisBridge candidate statements with cosines, the true
statement, the abstain flag for every alpha, and the exact text HypothesisBridge.format_context returns; plus the full-set summary for every alpha over all held-out stream epochs and all 5 draws, so the Space can show both. No EEG samples exist in this script's inputs or outputs.
usage: python scripts/10b_cinc2018_space_pack.py --emb-dir ~/steadystate-data/cinc2018_emb --out <scratch>/cinc_space_pack.npz"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ALPHAS = tuple(round(0.01 * i, 2) for i in range(1, 31))
K, KERNEL, DRAWS, N_PACK, PACK_SEED = 50, "ridge", 5, 200, 20261215


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("bridge10", Path(__file__).with_name("10_cinc2018_bridge.py"))
    b10 = importlib.util.module_from_spec(spec); sys.modules["bridge10"] = b10; spec.loader.exec_module(b10)  # type: ignore[union-attr]
    from steadystate import AdaptiveConformalRiskController, HypothesisBridge, fit_global_head

    S = [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(a.emb_dir.glob("*.npz"))]
    uniq = sorted({t for s in S for t in s["statements"].tolist()}); T = dict(zip(uniq, b10.text_embed(uniq)))
    stmt_stage = {t: b10.parse_stage(t) for t in uniq}
    folds = [[i for i in range(len(S)) if i % 5 == f] for f in range(5)]
    rec: list[dict] = []   # one row per stream epoch of every held-out subject (draw 0 hypotheses), plus per-draw coverage flags
    for f, test in enumerate(folds):
        train = [i for i in range(len(S)) if i not in test]
        Htr = np.concatenate([S[i]["h"] for i in train]).astype(np.float64); Ttr = [t for i in train for t in S[i]["statements"].tolist()]; ytr = np.concatenate([S[i]["stage"] for i in train]).astype(int)
        Etr = np.stack([T[t] for t in Ttr]); mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
        head = fit_global_head((Htr - mu) / sd, ytr, 5)
        Hte = np.concatenate([S[i]["h"] for i in test]).astype(np.float64); yte = np.concatenate([S[i]["stage"] for i in test]).astype(int)
        Tte = [t for i in test for t in S[i]["statements"].tolist()]; P0 = head.predict_proba((Hte - mu) / sd)
        in_corpus = np.array([t in set(Ttr) for t in Tte])
        hyps_draws, cov_stage, cov_stmt = [], [], []
        for d in range(DRAWS):
            rng = np.random.default_rng(1000 * f + 10 * K + d); pick = rng.choice(len(Htr), K, replace=False)
            br = HypothesisBridge.fit(Htr[pick], Etr[pick], h_pool=Htr, corpus_texts=Ttr, corpus_embs=Etr, kernel=KERNEL, gamma=1.0)
            hy = br.hypotheses(Hte, top_k=5); hyps_draws.append(hy)
            cov_stage.append(np.array([y in {stmt_stage[t] for t, _ in h} for y, h in zip(yte, hy)])); cov_stmt.append(np.array([t in {x for x, _ in h} for t, h in zip(Tte, hy)]))
        off = 0
        for i in test:
            n = len(S[i]["stage"]); sl = slice(off, off + n); c = max(int(0.2 * n), 50)
            ab = {}
            for al in ALPHAS:
                ctl = AdaptiveConformalRiskController(alpha_target=al, gamma=0.01); ctl.calibrate(P0[sl][:c], yte[sl][:c])
                ab[al] = ctl.evaluate_stream(P0[sl][c:], yte[sl][c:]).abstained
            for j in range(c, n):
                g = off + j
                rec.append({"sub": S[i]["id"], "fold": f, "start": float(S[i]["start_sec"][j]), "y": int(yte[g]), "p": P0[g], "stmt": Tte[g], "in_corpus": bool(in_corpus[g]), "ab": {al: bool(ab[al][j - c]) for al in ALPHAS},
                            "hy0": hyps_draws[0][g], "cov_stage": [bool(cov_stage[d][g]) for d in range(DRAWS)], "cov_stmt": [bool(cov_stmt[d][g]) for d in range(DRAWS)]})
            off += n
        print(f"fold {f} done, {len(rec)} stream epochs so far", flush=True)

    # ---- full-set summary per alpha (all stream epochs of all held-out subjects). Two aggregations: "pooled" = every epoch counted once; "report" = the 10_cinc2018_bridge.py definition
    # (windows handled: epoch-weighted over subjects; accuracies and top-5 coverage: the mean over per-subject values, and over the 5 draws for the coverages, subjects without a value skipped)
    subs = sorted({r["sub"] for r in rec}); full = {}
    y = np.array([r["y"] for r in rec]); corr = np.array([int(np.argmax(r["p"])) == r["y"] for r in rec]); sid = np.array([r["sub"] for r in rec]); incorp = np.array([r["in_corpus"] for r in rec])
    cs = np.array([r["cov_stage"] for r in rec]); cm = np.array([r["cov_stmt"] for r in rec])  # [n, draws]
    for al in ALPHAS:
        ab = np.array([r["ab"][al] for r in rec]); w = np.array([(sid == s).sum() for s in subs], float); abr = np.array([ab[sid == s].mean() for s in subs])
        acc_conf, stage_cov, stmt_cov = [], [], []
        for s in subs:
            m = sid == s
            acc_conf.append(corr[m & ~ab].mean() if (m & ~ab).any() else np.nan)
            for d in range(DRAWS):
                stage_cov.append(cs[m & ab, d].mean() if (m & ab).any() else np.nan)
                stmt_cov.append(cm[m & ab & incorp, d].mean() if (m & ab & incorp).any() else np.nan)
        full[al] = {"handled_pooled": float((~ab).mean()), "handled_report": float(1 - np.average(abr, weights=w)), "acc_handled_pooled": float(corr[~ab].mean()) if (~ab).any() else float("nan"), "acc_handled_report": float(np.nanmean(acc_conf)),
                    "acc_all_pooled": float(corr.mean()), "acc_all_report": float(np.mean([corr[sid == s].mean() for s in subs])), "escalated": float(ab.mean()), "n": int(len(ab)),
                    "top5_stage_pooled": float(cs[ab].mean()) if ab.any() else float("nan"), "top5_stage_report": float(np.nanmean(stage_cov)), "top5_stmt_report": float(np.nanmean(stmt_cov))}
        if round(al * 100) in (1, 5, 10, 20, 30):
            f_ = full[al]; print(f"alpha {al:.2f}: " + ", ".join(f"{k} {v:.3f}" for k, v in f_.items() if k != "n"), flush=True)

    # ---- seeded proportional stratified pick: strata = true stage x abstained at alpha 0.05, at least 3 per non-empty cell
    rng = np.random.default_rng(PACK_SEED)
    cell = np.array([r["y"] * 2 + int(r["ab"][0.05]) for r in rec]); counts = np.bincount(cell, minlength=10); quota = counts / counts.sum() * N_PACK
    take = np.floor(quota).astype(int); take = np.where(counts > 0, np.maximum(take, 3), 0)
    while take.sum() < N_PACK:
        take[int(np.argmax(np.where(counts > take, quota - take, -9)))] += 1
    while take.sum() > N_PACK:
        j = int(np.argmax(np.where(take > 3, take - quota, -9))); take[j] -= 1
    pick = np.sort(np.concatenate([rng.choice(np.where(cell == c)[0], take[c], replace=False) for c in range(10) if take[c]]))
    R = [rec[i] for i in pick]
    texts = sorted({t for r in R for t, _ in r["hy0"]} | {r["stmt"] for r in R}); tix = {t: i for i, t in enumerate(texts)}
    ctx = [HypothesisBridge.format_context(r["hy0"]) for r in R]
    out = {"texts": np.array(texts), "sub": np.array([r["sub"] for r in R]), "y": np.array([r["y"] for r in R], np.uint8), "p": np.stack([r["p"] for r in R]).astype(np.float16), "start_sec": np.array([r["start"] for r in R], np.float32),
           "true_stmt": np.array([tix[r["stmt"]] for r in R], np.uint16), "true_in_corpus": np.array([r["in_corpus"] for r in R]), "cand": np.array([[tix[t] for t, _ in r["hy0"]] for r in R], np.uint16), "cos": np.array([[c for _, c in r["hy0"]] for r in R], np.float32),
           "alphas": np.array(ALPHAS, np.float32), "abstain": np.array([[r["ab"][al] for al in ALPHAS] for r in R], bool), "context": np.array(ctx), "stages": np.array(b10.STAGES), "pack_seed": np.array(PACK_SEED),
           "pack_cells_total": counts, "pack_cells_taken": take}
    for key in ("handled_pooled", "handled_report", "acc_handled_pooled", "acc_handled_report", "acc_all_pooled", "acc_all_report", "escalated", "top5_stage_pooled", "top5_stage_report", "top5_stmt_report"):
        out[f"full_{key}"] = np.array([full[al][key] for al in ALPHAS], np.float32)
    out["full_n"] = np.array(full[ALPHAS[0]]["n"]); out["n_subjects"] = np.array(len(subs))
    a.out.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, **out)
    print(f"packed {len(R)} of {len(rec)} epochs; wrote {a.out} ({a.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
