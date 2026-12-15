#!/usr/bin/env python3
"""METHOD 2, middle-layer spectral un-collapsing (`h_layers`). PRE-REGISTERED before any layer-arm score existed (this header was written first and is not edited afterwards).

Cached shards carry h_layers = [N, 3, D] (three pooled blocks; only L = 3 layers exist on disk, there is no deeper stack to search). For CBraMod h_layers[:, 0] is identical to h_last; for LaBraM and universal-brain the three
blocks are distinct from h_last. Candidate "middle" layers are therefore {1, 2} for CBraMod and {0, 1, 2} for LaBraM / universal-brain (detected by array equality with h_last, not assumed).

Step 1 (zero-score spectral X-ray, written to results/sprint/22b_xray.md BEFORE any solver runs): effective_rank_raw, effective_rank_z and relative_spread (definitions of scripts/14 and 18b, on an evenly spaced <= 20,000-row
pooled sample) for h_last and every layer of h_layers, per encoder per cohort (CHB-MIT, Siena, Helsinki, Sleep-EDF).

Step 2 (arms, all through the unchanged 06a pipeline: LOSO per-dimension z-score from the other shards, M0, anchored patch M2 on `select`, fail-closed gate on `certify`, M3; CHB-MIT, reference stride 1 as in the locked baseline):
  last           h_last (parity-checked baseline)
  best_mid       the single candidate layer l* with the highest POOLED SELECT-slice valid-FROC sensitivity of M3 at mean FA/h <= 0.25 (pooled detections / events, false alarms / hours, predicted-positive fraction <= 5%);
                 one global l* per encoder; ties and the no-feasible case go to the lowest layer index. Every candidate layer is also reported on test, descriptively.
  mid_plus_last  [h_{l*}, h_last]; each block is per-dimension z-scored by the LOSO reference, which makes every block unit-RMS (the plan's unit-RMS rescaling is exactly that standardization), then the solver L2-normalises
  top3_erank_avg the unweighted mean of the (up to) 3 layers with the highest reference effective_rank_raw. Only 3 layers are cached, so this is the mean of all three stored layers (the rank ordering is label-free and logged); the
                 deviation from the plan's "top 3 of L" is forced by the cache, not by results.
  SELECTED ARM   among {best_mid, mid_plus_last, top3_erank_avg}: the one with the highest pooled select-slice valid-FROC at <= 0.25 FA/h (ties in that order); this is the arm the bar is tested on. All arms are reported on test.

PASS BAR (Method 2). The selected layer arm beats `last` on CHB-MIT valid-FROC sensitivity at mean FA/h <= 0.25 OR <= 0.50 with the paired 95% CI strictly above 0 (difference > 0 and lower bound > 0; paired subject bootstrap,
10,000 resamples, seed 20261214) on AT LEAST 2 OF THE 3 ENCODERS; OR (CBraMod only) the selected CBraMod arm beats `last` on BOTH CHB-MIT and Sleep-EDF macro-F1 of M3 (test slice / Night 2, per-subject, paired CI > 0 on each).
Sleep-EDF uses the 02_run_benchmark protocol (session split, 5 classes, critical class N1, reference stride 1), with the same arm definition (l* from the CBraMod CHB-MIT select). If the bar is not met the method FAILS; no rescue.
usage: python scripts/22b_hlayers_probe.py [--xray-only] [--skip-sleep]"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import _eval_common as E  # noqa: E402

DATA = Path.home() / "steadystate-data"
OUT = Path(__file__).resolve().parents[1] / "results/sprint"
CHB = {"cb": ("CBraMod", DATA / "embeddings/cbramod/chb-mit"), "lb": ("LaBraM", DATA / "combined/labram/chb-mit"), "ub": ("universal-brain", DATA / "combined/universal-brain/chb-mit")}
XRAY = [("CHB-MIT", "CBraMod", CHB["cb"][1]), ("CHB-MIT", "LaBraM", CHB["lb"][1]), ("CHB-MIT", "universal-brain", CHB["ub"][1]),
        ("Siena", "CBraMod", DATA / "siena/emb/pre"), ("Helsinki", "CBraMod", DATA / "helsinki/emb/pre"), ("Helsinki", "LaBraM", DATA / "helsinki/emb/lb"),
        ("Sleep-EDF", "CBraMod", DATA / "embeddings/cbramod/sleep-edf"), ("Sleep-EDF", "LaBraM", DATA / "embeddings/labram/sleep-edf")]
SLEEP_KEYS = ["Wake", "N1", "N2", "N3", "REM"]


def sample_rows(shards: list[dict], getter, target: int = 20000) -> np.ndarray:
    total = sum(len(s["y"]) for s in shards); k = max(1, int(np.ceil(total / target)))
    return np.concatenate([getter(s)[::k] for s in shards])


def xray() -> tuple[list[str], dict]:
    md = ["## Spectral X-ray (before any solver)", "", "effective_rank_raw / effective_rank_z / relative_spread, evenly spaced <= 20,000-row pooled sample per cohort; `collapsed` = non-finite, spread <= 1e-2 or raw rank < 2. Layer 0 is the deepest block.", "",
          "| cohort | encoder | feature | dim | rows | effective_rank_raw | effective_rank_z | relative_spread | collapsed |", "|---|---|---|---|---|---|---|---|---|"]
    js = {}
    for coh, enc, path in XRAY:
        sh = E.load_cohort_shards(path, with_layers=True); same0 = bool(np.array_equal(sh[0]["h_layers"][:, 0], sh[0]["h_last"]))
        feats = [("h_last", lambda s: s["h_last"])] + [(f"layer {l}" + (" (= h_last)" if l == 0 and same0 else ""), (lambda l: lambda s: s["h_layers"][:, l])(l)) for l in range(sh[0]["h_layers"].shape[1])]
        for nm, get in feats:
            r = E.representation_health(sample_rows(sh, get)); js[f"{coh}|{enc}|{nm}"] = r
            md.append(f"| {coh} | {enc} | {nm} | {r['dim']} | {r['n_rows']} | {r['effective_rank_raw']:.2f} | {r['effective_rank_z']:.2f} | {r['relative_spread']:.4g} | {r['collapsed']} |")
            print(md[-1], flush=True)
        del sh
    return md, js


def features(shards: list[dict], arm: str, lstar: int | None) -> list[np.ndarray]:
    out = []
    for s in shards:
        L = s["h_layers"]
        if arm == "last":
            X = s["h_last"]
        elif arm.startswith("layer"):
            X = L[:, int(arm[5:])]
        elif arm == "best_mid":
            X = L[:, lstar]
        elif arm == "mid_plus_last":
            X = np.concatenate([L[:, lstar], s["h_last"]], axis=1)
        elif arm == "top3_erank_avg":
            X = L.astype(np.float64).mean(1).astype(np.float32)
        else:
            raise ValueError(arm)
        out.append(np.ascontiguousarray(X, dtype=np.float32))
    return out


def run_arm_chb(enc: str, shards: list[dict], arm: str, lstar: int | None, tag: str) -> dict:
    Xs = features(shards, arm, lstar)
    P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "window_sec": s["window_sec"], "X": X} for s, X in zip(shards, Xs)]; res = {}
    for i, p in enumerate(P):
        sp = E.patient_split(p)
        if sp is None:
            continue
        t1 = time.time(); ctx = E.build_loso_ctx(P, i, cache=OUT / "cache" / f"{enc}_{tag}"); b = E.fit_m3(ctx, p["X"], p["y"], sp)
        res[p["id"]] = {"sel": E.slice_streams(p, sp, "sel"), "tst": E.slice_streams(p, sp, "tst"), "m3_sel": b["m3_sel"], "m3_tst": b["m3_tst"], "m0_tst": b["m0_tst"], "gate": b["gate"], "y_tst_pred": (b["m3_tst"] > 0.5), "y_tst": p["y"][sp.test]}
        print(f"  [{enc}/{tag}] {p['id']}: gate {b['gate']} ({time.time() - t1:.0f}s)", flush=True)
    return res


def curves_of(res: dict, sl: str, b4: bool = False):
    ids = list(res); S = [res[i][sl] for i in ids]
    return E.froc_curves(S, [res[i][f"m3_{sl}"] for i in ids], fb_scores=[res[i]["m0_tst"] for i in ids] if b4 else None)


def run_sleep(shards_by_arm: dict, arms: list[str], lstar: int, tag: str) -> dict:
    """per-subject macro-F1 of M0 and M3 on Night 2 for each arm (CBraMod Sleep-EDF, 5 classes, 02_run_benchmark protocol)"""
    out = {a: {} for a in arms}
    for arm in arms:
        sh = shards_by_arm["shards"]; Xs = features(sh, arm, lstar if arm != "last" else None)
        P = [{"id": s["id"], "ts": s["ts"], "y": s["y"], "session": s["session"], "window_sec": s["window_sec"], "X": X} for s, X in zip(sh, Xs)]
        for i, p in enumerate(P):
            sp = E.sleep_split(p)
            if sp is None:
                continue
            ctx = E.build_loso_ctx(P, i, cache=OUT / "cache" / f"sleep_cb_{arm}", n_classes=5); b = E.fit_m3_multi(ctx, p["X"], p["y"], sp, SLEEP_KEYS)
            yt = p["y"][sp.test]
            out[arm][p["id"]] = {"m0": E.macro_f1(yt, b["p0_tst"].argmax(1), 5), "m3": E.macro_f1(yt, b["p3_tst"].argmax(1), 5), "gate": b["gate"]}
        print(f"  [sleep cb/{arm}] {len(out[arm])} subjects, gate pass rate {np.mean([v['gate'] for v in out[arm].values()]):.2f}, mean macro-F1 M0 {np.mean([v['m0'] for v in out[arm].values()]):.4f} M3 {np.mean([v['m3'] for v in out[arm].values()]):.4f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--xray-only", action="store_true"); ap.add_argument("--skip-sleep", action="store_true"); ap.add_argument("--skip-xray", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.skip_xray:
        md, js = xray(); (OUT / "22b_xray.md").write_text("\n".join(md) + "\n"); (OUT / "22b_xray.json").write_text(json.dumps(js, indent=1))
    if a.xray_only:
        return
    report = ["# Method 2: h_layers probe (scripts/22b_hlayers_probe.py)", "", (OUT / "22b_xray.md").read_text(), ""]; summary: dict = {}
    sel_arm: dict = {}
    for enc, (name, path) in CHB.items():
        t0 = time.time(); shards = E.load_cohort_shards(path, with_layers=True)
        distinct = not np.array_equal(shards[0]["h_layers"][:, 0], shards[0]["h_last"]); cand = [0, 1, 2] if distinct else [1, 2]
        # label-free layer ranking by reference effective rank (all shards pooled is a reference-side quantity: no labels; logged for top3_erank_avg)
        er = {l: E.representation_health(sample_rows(shards, lambda s, l=l: s["h_layers"][:, l]))["effective_rank_raw"] for l in range(3)}
        arms = {"last": run_arm_chb(enc, shards, "last", None, "last")}
        for l in cand:
            arms[f"layer{l}"] = run_arm_chb(enc, shards, f"layer{l}", None, f"layer{l}")
        ids = list(arms["last"]); sel25 = {l: E.pooled_stat(curves_of(arms[f"layer{l}"], "sel"), 0.25) for l in cand}
        lstar = max(cand, key=lambda l: (sel25[l] if np.isfinite(sel25[l]) else -1.0, -l))
        arms["best_mid"] = arms[f"layer{lstar}"]
        arms["mid_plus_last"] = run_arm_chb(enc, shards, "mid_plus_last", lstar, f"mid_plus_last_l{lstar}")
        arms["top3_erank_avg"] = run_arm_chb(enc, shards, "top3_erank_avg", None, "top3avg")
        sel_stat = {a_: E.pooled_stat(curves_of(arms[a_], "sel"), 0.25) for a_ in ("best_mid", "mid_plus_last", "top3_erank_avg")}
        order = ["best_mid", "mid_plus_last", "top3_erank_avg"]; chosen = max(order, key=lambda a_: (sel_stat[a_] if np.isfinite(sel_stat[a_]) else -1.0, -order.index(a_)))
        sel_arm[enc] = {"lstar": lstar, "chosen": chosen}
        pickle.dump({"arms": arms, "lstar": lstar, "chosen": chosen, "sel25_layers": sel25, "sel_stat": sel_stat, "erank": er}, open(OUT / f"22b_{enc}.pkl", "wb"))
        C = {k: curves_of(v, "tst") for k, v in arms.items()}; CB4 = {"last + B4": curves_of(arms["last"], "tst", True), f"selected ({chosen}) + B4": curves_of(arms[chosen], "tst", True)}
        W = E.boot_weights(len(ids))
        report += [f"### CHB-MIT {name} (n = {len(ids)}: {', '.join(ids)}; shard folder `{E.find_shard_dir(path)}`; {len(shards)} shards; reference stride 1)", "",
                   f"Candidate layers {cand}; reference effective_rank_raw of the stored layers: " + ", ".join(f"layer {l} {er[l]:.2f}" for l in range(3)) + ". Pooled select-slice valid-FROC at <= 0.25 FA/h per candidate layer: " + ", ".join(f"layer {l} {sel25[l]:.3f}" for l in cand) + f" -> l* = {lstar}. "
                   "Pooled select-slice valid FROC of the arms: " + ", ".join(f"{k} {v:.3f}" for k, v in sel_stat.items()) + f" -> **selected arm {chosen}**.", "",
                   "Valid-FROC sensitivity (M3), test slice, difference vs `last` [paired 95% CI; drop = bootstrap draws without a feasible point]:", "", "| arm | <= 0.25 | <= 0.35 | <= 0.50 |", "|---|---|---|---|"]
        show = {k: C[k] for k in ["last", *[f"layer{l}" for l in cand], "best_mid", "mid_plus_last", "top3_erank_avg"] if not (k == "best_mid")}
        show[f"best_mid (= layer{lstar})"] = C["best_mid"]
        report += E.froc_rows(show, "last", E.BUDGETS)
        report += E.froc_rows({"last + B4": CB4["last + B4"], f"selected ({chosen}) + B4": CB4[f"selected ({chosen}) + B4"]}, "last + B4", E.BUDGETS)
        r25, r50 = E.paired_froc_ci(C[chosen], C["last"], 0.25, W), E.paired_froc_ci(C[chosen], C["last"], 0.50, W)
        win = bool((r25["diff"] > 0 and r25["lo"] > 0) or (r50["diff"] > 0 and r50["lo"] > 0))
        j5 = E.J5
        report += ["", f"Operating point tau = 0.5, mean over patients (sensitivity / FA/h / worst FA/h): " + "; ".join(f"{k}: {np.nanmean(c['sens'][:, j5]):.3f} / {c['fa'][:, j5].mean():.2f} / {c['fa'][:, j5].max():.2f}" for k, c in show.items()), "",
                   f"Gate pass counts: " + ", ".join(f"{k} {sum(v['gate'] for v in arms[k].values())}/{len(ids)}" for k in ("last", "best_mid", "mid_plus_last", "top3_erank_avg")) + ".",
                   f"**Selected arm {chosen} vs last: <= 0.25 {r25['diff']:+.3f} [{r25['lo']:+.3f}, {r25['hi']:+.3f}] (drop {r25['n_drop']}); <= 0.50 {r50['diff']:+.3f} [{r50['lo']:+.3f}, {r50['hi']:+.3f}] (drop {r50['n_drop']}) -> {'beats last' if win else 'does not beat last'} under the bar.**", ""]
        # macro-F1 on the test slice (CHB-MIT, window level, per patient)
        mf = {k: np.array([E.macro_f1(v[i]["y_tst"], v[i]["y_tst_pred"].astype(int), 2) for i in ids]) for k, v in arms.items() if k in ("last", chosen)}
        mf_d = E.paired_subject_bootstrap(mf[chosen], mf["last"])
        report += [f"CHB-MIT test-slice macro-F1 (M3 at tau 0.5, per patient mean): last {mf['last'].mean():.4f}, {chosen} {mf[chosen].mean():.4f}, difference {E.fmt_ci(mf_d[:3], 4)}.", ""]
        summary[enc] = {"lstar": lstar, "chosen": chosen, "froc25": r25, "froc50": r50, "win": win, "macro_f1_chb": mf_d[:3], "n": len(ids), "sel25_layers": sel25, "sel_stat": sel_stat}
        (OUT / "22b_report.md").write_text("\n".join(report) + "\n"); print(f"[{enc}] done in {time.time() - t0:.0f}s: l*={lstar}, selected {chosen}, win={win}", flush=True); del shards
    # second route: Sleep-EDF macro-F1 on CBraMod
    second = False
    if not a.skip_sleep:
        sh = E.load_cohort_shards(DATA / "embeddings/cbramod/sleep-edf", with_layers=True); lstar = sel_arm["cb"]["lstar"]; chosen = sel_arm["cb"]["chosen"]
        sl = run_sleep({"shards": sh}, ["last", chosen], lstar, "cb")
        common = sorted(set(sl["last"]) & set(sl[chosen])); d3 = E.paired_subject_bootstrap(np.array([sl[chosen][i]["m3"] for i in common]), np.array([sl["last"][i]["m3"] for i in common])); d0 = E.paired_subject_bootstrap(np.array([sl[chosen][i]["m0"] for i in common]), np.array([sl["last"][i]["m0"] for i in common]))
        report += ["### Sleep-EDF CBraMod (75 subjects, 30 s windows, Night 2 test; shard folder `" + str(E.find_shard_dir(DATA / "embeddings/cbramod/sleep-edf")) + "`)", "",
                   f"n = {len(common)} subjects. macro-F1 of M3 (gate pass rate last {np.mean([sl['last'][i]['gate'] for i in common]):.2f}, {chosen} {np.mean([sl[chosen][i]['gate'] for i in common]):.2f}): last {np.mean([sl['last'][i]['m3'] for i in common]):.4f}, {chosen} {np.mean([sl[chosen][i]['m3'] for i in common]):.4f}, difference {E.fmt_ci(d3[:3], 4)}. M0 macro-F1 difference {E.fmt_ci(d0[:3], 4)}.", ""]
        second = bool(summary["cb"]["macro_f1_chb"][1] > 0 and d3[1] > 0)
        summary["sleep_cb"] = {"m3_diff": d3[:3], "m0_diff": d0[:3], "n": len(common)}
    wins = [e for e in ("cb", "lb", "ub") if summary[e]["win"]]
    passed = len(wins) >= 2 or second
    report += ["## Verdict against the pre-registered bar", "", f"- CHB-MIT valid-FROC: selected arm beats `last` (CI > 0 at <= 0.25 or <= 0.50) on {len(wins)}/3 encoders ({', '.join(wins) or 'none'}); need 2.", f"- Second route (CBraMod macro-F1 on both CHB-MIT and Sleep-EDF, CI > 0 on each): {'met' if second else 'not met' + (' (not run)' if a.skip_sleep else '')}.", f"- Method 2: **{'PASS' if passed else 'FAIL'}**", ""]
    summary["verdict"] = {"wins": wins, "second_route": second, "pass": passed}
    (OUT / "22b_report.md").write_text("\n".join(report) + "\n"); (OUT / "22b_summary.json").write_text(json.dumps(summary, indent=1, default=float)); print("\n".join(report[-6:]))


if __name__ == "__main__":
    main()
