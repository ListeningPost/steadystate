#!/usr/bin/env python3
"""PRE-REGISTERED test: does a 2 s hop plus causal k-of-m persistence lift CBraMod's valid-FROC sensitivity at low false-alarm budgets? (written before any dense score existed)

Hypothesis. With non-overlapping 8 s windows, requiring 2 consecutive positives forces a seizure to dominate 16 s and costs sensitivity (2of2 on universal-brain-base: 0.817 -> 0.728 at 1.05 -> 0.36 FA/h). At a 2 s hop a 20 s seizure spans 8 to 10 consecutive windows
and a 3 s electrode pop spans 1 or 2, so k-of-m persistence over several hops might remove transients without clipping seizures. No new head, no GRU: the same linear M3 as the baseline, scored on denser windows.

Arms (CBraMod, CHB-MIT, the 17 usable patients, M3 = certified patch or M0 when the gate refuses, single-window features, 60 s re-paged alarms, mean over patients):
  baseline   the locked 8 s non-overlapping run (results/eng/cb_scores_s1), no persistence. Its valid-FROC sensitivity at mean FA/h <= 0.25 is 0.3958.
  dense      06a_fit_scores.py --ref-stride 4 on the 2 s hop shards (the same reference size as the baseline), then persistence rule (k, m) applied to the per-window decision score > tau, causal within a recording segment
             (a gap of more than 9 s resets history; windows without a full history of m windows count as not positive).
Persistence grid, fixed in advance (PLAN-steadystate-false-alarms-jepa.md, Track FA3): (k, m) in {(2,2), (3,4), (4,5), (5,6)} are the selectable rules. (1,1) is the control for the stride effect alone and is never selected. Exploratory rules
(2,3), (3,5), (5,8), (6,10), (8,10) are reported descriptively and are never selected.
Selection of (k, m): ON THE SELECT SLICES ONLY. For each selectable rule compute the pooled select-slice valid FROC over the same fixed tau grid (pooled detected / events and pooled false alarms / hours; valid = pooled predicted-positive fraction <= 5%) and take the best
sensitivity at pooled select FA/h <= 0.25; pick the rule with the highest value. If no rule has a feasible point, fall back to: at tau 0.5, the highest pooled select sensitivity subject to pooled select FA/h <= 0.50. Ties go to the smaller m. Nothing on the test slices is used to pick a rule.
FROC. The same fixed logit grid as 06b (z from -8 to 14, 89 points, tau = sigmoid(z)), same for every arm; a point is valid when the mean predicted-positive fraction is <= 5%. The statistic is the best mean event sensitivity among valid points with
mean FA/h at or below the budget (oracle over tau on the test streams for BOTH arms, so the comparison is like for like).
B4 watchdog (for bar B): K = 2 alarms per hour, falls back to the same-rule decision of M0 at the fixed tau 0.5 for 60 minutes (06b's watchdog, imported unchanged).
PASS BAR (approved 2026-12-14, as written in the plan file). The test passes if EITHER
  A. the selected dense rule's valid-FROC sensitivity at mean FA/h <= 0.25 is at least +0.15 above the baseline's, with the paired 95% CI of the difference above 0 (patients resampled, 10,000 times, both arms' statistics recomputed on every resample); OR
  B. the selected dense rule WITH the B4 watchdog holds a valid-FROC mean event sensitivity >= 0.65 at mean FA/h <= 0.35 and worst-patient FA/h <= 1.5.
Reported but not part of the bar: every rule (descriptive), the (1,1) control, the non-oracle operating point at tau 0.5, and per-patient numbers. If neither A nor B holds, the dense stride is a documented negative result and nothing changes in the library.
Revision note: an earlier draft of this docstring used the grid {(1,1),(2,3),(3,5),(4,5),(5,8),(6,10),(8,10)}, a different selection rule and bar B without B4; it was replaced by the plan file's version before any dense score existed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steadystate.events import event_metrics

GAP = 9.0
ZGRID = np.linspace(-8.0, 14.0, 89)
TAUS = 1.0 / (1.0 + np.exp(-ZGRID))
GRID = ((2, 2), (3, 4), (4, 5), (5, 6))
EXTRA = ((2, 3), (3, 5), (5, 8), (6, 10), (8, 10))
CONTROL = (1, 1)
SCORE = "single_m3"


def seg_start(ts: np.ndarray) -> np.ndarray:
    new = np.r_[True, np.diff(ts) > GAP]
    return np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))


def k_of_m(raw: np.ndarray, ts: np.ndarray, k: int, m: int) -> np.ndarray:
    """alarm at t when at least k of the last m windows (including t) are positive, all inside t's recording segment; fewer than m windows of history never alarm"""
    if (k, m) == (1, 1):
        return raw
    t = np.arange(len(raw)); ss = seg_start(ts)
    c = np.r_[0, np.cumsum(raw.astype(np.int64))]
    lo = np.maximum(t - m + 1, 0)
    full = (t - m + 1) >= ss
    return full & ((c[t + 1] - c[lo]) >= k)


def ev(d: dict, sl: str, pred: np.ndarray):
    return event_metrics(d[f"ts_{sl}"], d[f"y_{sl}"], pred.astype(int), window_sec=float(d["window_sec"]), alarm_mode="repaged")


def load(dir_: Path) -> list[dict]:
    return [dict(np.load(f, allow_pickle=False)) | {"id": f.stem} for f in sorted(dir_.glob("chb*.npz"))]


def curves(D: list[dict], k: int, m: int) -> dict[str, np.ndarray]:
    """per patient and tau: event sensitivity, false alarms per hour, predicted-positive fraction on the TEST slice"""
    sens = np.zeros((len(D), len(TAUS))); fa = np.zeros_like(sens); ppf = np.zeros_like(sens)
    for i, d in enumerate(D):
        sc = d[f"{SCORE}_tst"]
        for j, tau in enumerate(TAUS):
            pr = k_of_m(sc > tau, d["ts_tst"], k, m)
            e = ev(d, "tst", pr); sens[i, j], fa[i, j], ppf[i, j] = e.sensitivity, e.fa_per_hour, pr.mean()
    return {"sens": sens, "fa": fa, "ppf": ppf}


def stat(c: dict[str, np.ndarray], idx: np.ndarray, budget: float) -> float:
    s, f, p = (c[k][idx].mean(0) for k in ("sens", "fa", "ppf"))
    ok = (p <= 0.05) & (f <= budget)
    return float(s[ok].max()) if ok.any() else float("nan")


def select_rule(D: list[dict]) -> tuple[tuple[int, int], dict]:
    """pooled select-slice valid FROC at FA/h <= 0.25 per selectable rule; fallback: tau 0.5, best sensitivity at FA/h <= 0.50"""
    froc, fb = {}, {}
    for k, m in GRID:
        det = np.zeros(len(TAUS)); n_ev = 0.0; fa = np.zeros(len(TAUS)); ppf = np.zeros(len(TAUS)); n_win = 0.0; hrs = 0.0
        for d in D:
            sc, ts = d[f"{SCORE}_sel"], d["ts_sel"]
            for j, tau in enumerate(TAUS):
                pr = k_of_m(sc > tau, ts, k, m); e = ev(d, "sel", pr)
                det[j] += e.detected; fa[j] += e.false_alarms; ppf[j] += pr.sum()
                if j == 0:
                    n_ev += e.n_events; hrs += e.hours; n_win += len(sc)
        sens, fah, pp = det / max(n_ev, 1), fa / max(hrs, 1e-9), ppf / max(n_win, 1)
        ok = (pp <= 0.05) & (fah <= 0.25)
        froc[(k, m)] = float(sens[ok].max()) if ok.any() else float("nan")
        j5 = int(np.argmin(np.abs(TAUS - 0.5))); fb[(k, m)] = (float(sens[j5]), float(fah[j5]))
    feas = [(froc[r], -r[1], r) for r in GRID if np.isfinite(froc[r])]
    if feas:
        return max(feas)[2], {"select_froc_0.25": froc, "select_tau0.5": fb, "criterion": "pooled select valid FROC at FA/h <= 0.25"}
    cand = [(fb[r][0], -r[1], r) for r in GRID if fb[r][1] <= 0.5]
    return (max(cand)[2] if cand else GRID[0]), {"select_froc_0.25": froc, "select_tau0.5": fb, "criterion": "fallback: tau 0.5, FA/h <= 0.50"}


def b4_curve(D: list[dict], k: int, m: int) -> dict[str, np.ndarray]:
    """test-slice sensitivity, FA/h and predicted-positive fraction per patient and tau for the rule + the B4 watchdog (K = 2, fallback to M0 at tau 0.5 with the same rule)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("lev06b", Path(__file__).with_name("06b_levers.py")); lev = importlib.util.module_from_spec(spec); spec.loader.exec_module(lev)
    sens = np.zeros((len(D), len(TAUS))); fa = np.zeros_like(sens); ppf = np.zeros_like(sens)
    for i, d in enumerate(D):
        fb = k_of_m(d["single_m0_tst"] > 0.5, d["ts_tst"], k, m)
        for j, tau in enumerate(TAUS):
            main = k_of_m(d[f"{SCORE}_tst"] > tau, d["ts_tst"], k, m)
            pr, _ = lev.watchdog(main, fb, d["ts_tst"], 2)
            e = ev(d, "tst", pr); sens[i, j], fa[i, j], ppf[i, j] = e.sensitivity, e.fa_per_hour, pr.mean()
    return {"sens": sens, "fa": fa, "ppf": ppf}


def stat_b(c: dict[str, np.ndarray], idx: np.ndarray, budget: float = 0.35, worst: float = 1.5) -> float:
    s_, f_, p_ = (c[x][idx].mean(0) for x in ("sens", "fa", "ppf")); mx = c["fa"][idx].max(0)
    ok = (p_ <= 0.05) & (f_ <= budget) & (mx <= worst)
    return float(s_[ok].max()) if ok.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-scores", type=Path, required=True); ap.add_argument("--baseline-scores", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--skip-b4", action="store_true", help="smoke tests only: skip the (slow) watchdog curve; the verdict is then not valid")
    a = ap.parse_args()
    dense, base = load(a.dense_scores), load(a.baseline_scores)
    ids = sorted({d["id"] for d in dense} & {d["id"] for d in base})
    dense = [d for d in dense if d["id"] in ids]; base = [d for d in base if d["id"] in ids]
    rule, sel = select_rule(dense); sel_name = f"{rule[0]}of{rule[1]}"
    cb = curves(base, 1, 1)
    rules = [CONTROL, *GRID, *EXTRA]
    arms = {f"{k}of{m}": curves(dense, k, m) for k, m in rules}
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(ids), len(ids)) for _ in range(10000)]
    allidx = np.arange(len(ids))
    out = {"patients": ids, "selected_rule": sel_name, "selection": {k: {f"{r[0]}of{r[1]}": v for r, v in d.items()} if isinstance(d, dict) else d for k, d in sel.items()}}
    md = [f"# Dense stride (2 s hop) + k-of-m persistence, CBraMod, {len(ids)} patients", "", f"Selected on the select slices ({sel['criterion']}): **{rule[0]}-of-{rule[1]}**.", "",
          "| rule | select valid-FROC sens at pooled FA/h <= 0.25 | select sens / FA/h at tau 0.5 |", "|---|---|---|"]
    md += [f"| {k}of{m}{' (selected)' if (k, m) == rule else ''} | {sel['select_froc_0.25'][(k, m)]:.3f} | {sel['select_tau0.5'][(k, m)][0]:.3f} / {sel['select_tau0.5'][(k, m)][1]:.2f} |" for k, m in GRID]
    md += ["", "## Valid-FROC sensitivity on test (oracle tau, mean FA/h budget)", "", "| arm | <= 0.25 FA/h | <= 0.35 | <= 0.50 | diff vs baseline at <= 0.25 (paired 95% CI) |", "|---|---|---|---|---|"]
    b25 = stat(cb, allidx, 0.25)
    md.append(f"| baseline (8 s, no persistence) | {b25:.3f} | {stat(cb, allidx, 0.35):.3f} | {stat(cb, allidx, 0.5):.3f} | |")
    res = {}
    for name, c in arms.items():
        s25 = stat(c, allidx, 0.25)
        d = np.array([stat(c, i, 0.25) - stat(cb, i, 0.25) for i in boot])
        lo, hi = np.nanpercentile(d, [2.5, 97.5]); res[name] = (s25, s25 - b25, lo, hi)
        tag = " (selected)" if name == sel_name else (" (control: stride only)" if name == "1of1" else (" (exploratory)" if name in [f"{k}of{m}" for k, m in EXTRA] else ""))
        md.append(f"| dense {name}{tag} | {s25:.3f} | {stat(arms[name], allidx, 0.35):.3f} | {stat(arms[name], allidx, 0.5):.3f} | {s25 - b25:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    s25, dlt, lo, hi = res[sel_name]
    if a.skip_b4:
        sb = float("nan"); bsens = None
    else:
        bc = b4_curve(dense, *rule); sb = stat_b(bc, allidx); j = int(np.argmin(np.abs(TAUS - 0.5)))
        bsens = (float(bc["sens"][:, j].mean()), float(bc["fa"][:, j].mean()), float(bc["fa"][:, j].max()))
    A = bool(np.isfinite(dlt) and dlt >= 0.15 and lo > 0); B = bool(np.isfinite(sb) and sb >= 0.65)
    c = arms[sel_name]; j = int(np.argmin(np.abs(TAUS - 0.5)))
    md += ["", f"Non-oracle point (selected rule, tau 0.5, no watchdog; not part of the bar): sensitivity {c['sens'][:, j].mean():.3f}, mean FA/h {c['fa'][:, j].mean():.2f}, worst patient {c['fa'][:, j].max():.2f}."]
    if bsens:
        md.append(f"Non-oracle point with the B4 watchdog (tau 0.5; not part of the bar): sensitivity {bsens[0]:.3f}, mean FA/h {bsens[1]:.2f}, worst patient {bsens[2]:.2f}.")
    md += ["", "## Verdict against the pre-registered bar", "", f"- A (>= +0.15 over {b25:.3f} at <= 0.25 FA/h with the paired CI above 0): selected {sel_name} gives {s25:.3f}, difference {dlt:+.3f} [{lo:+.3f}, {hi:+.3f}] -> **{'PASS' if A else 'no'}**",
           f"- B (selected rule + B4: >= 0.65 sensitivity at mean FA/h <= 0.35 and worst patient <= 1.5): {sb:.3f} -> **{'PASS' if B else 'no'}**", f"- Overall: **{'PASS' if (A or B) else 'FAIL: documented negative result, nothing changes in the library'}**" + (" (SMOKE RUN, B4 skipped: not a verdict)" if a.skip_b4 else "")]
    out |= {"A": A, "B": B, "baseline_0.25": b25, "selected_0.25": s25, "selected_B4": sb, "diff_0.25": [dlt, lo, hi], "b4_tau0.5": bsens}
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text("\n".join(md)); a.report.with_suffix(".json").write_text(json.dumps(out, indent=1, default=str)); print("\n".join(md))


if __name__ == "__main__":
    main()
