"""Shared multi-cohort evaluation harness for the method sprint (Helper 1). Self-contained on top of `src/steadystate/`; it reproduces, and never changes, the locked evaluation semantics
of scripts/06a_fit_scores.py, 06b_levers.py (watchdog), 13_dense_persistence.py (valid FROC) and 16_compare_froc.py (paired bootstrap).

  * load_cohort_shards(path, window_sec=None): deterministic `*.npz` glob, `timestamp_sec` (fallback `ts`), `window_sec` from the shard folder's manifest.json / cohort_manifest.json or from the explicit argument.
    There is NO silent 8.0 fallback: if neither exists the call raises. Accepts any explicit path; a folder with no shards of its own is searched for exactly one sub-folder that has them
    (the Siena `emb/pre/siena/` and Helsinki `emb/pre/cbramod/helsinki/` layouts). `option_keys` in the shards are class names, they do not record the window length.
  * representation_health(h): float64 effective_rank_raw / effective_rank_z / relative_spread (definitions of scripts/14 and 18b) and a `collapsed` flag.
  * valid FROC: 89 thresholds tau = sigmoid(z), z in linspace(-8, 14, 89); a point is valid when the mean predicted-positive fraction is <= 5%; statistic = best mean event sensitivity among valid points
    whose mean FA/h is <= budget; 60 s re-paged alarms (steadystate.events.event_metrics, alarm_mode="repaged").
  * watchdog_b4: the B4 watchdog of 06b (K alarms per hour, 60 min fallback to M0 at tau 0.5), event-sparse implementation, verified equal to the 06b loop by `watchdog_reference`.
  * paired_subject_bootstrap / paired_froc_ci: 10,000 subject-level resamples, percentile 95% CI, and the number of resamples dropped because an arm had no feasible FROC point (the conditional-drop count).
  * the LOSO M0 -> anchored patch -> certify pipeline of 06a (`build_loso_ctx`, `fit_m3`), with an on-disk cache of the reference fits.
"""
from __future__ import annotations

import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")  # the shared Mac: at most 4 threads unless the caller says otherwise

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from steadystate import CertificationPolicy, certify_patch, compute_anchor_stats, fit_anchored_patch, fit_global_head, fit_naive_probe
from steadystate.events import event_metrics
from steadystate.solver import AnchorStats, GlobalHead
from steadystate.splits import SkipSubject, split_subject

GAP = 9.0
ZGRID = np.linspace(-8.0, 14.0, 89)
TAUS = 1.0 / (1.0 + np.exp(-ZGRID))
J5 = int(np.argmin(np.abs(TAUS - 0.5)))
BUDGETS = (0.25, 0.35, 0.50)
PPF_MAX = 0.05
N_BOOT = 10_000
SEED = 20261214
OPTION_KEYS = ["non_seizure", "seizure"]
POLICY = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=(1,), min_support_to_gate=3)

# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# loading
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def find_shard_dir(path: str | Path) -> Path:
    """`path` itself when it holds shards, else the single sub-folder that does (any depth); anything else is an error."""
    p = Path(path).expanduser()
    if not p.is_dir():
        raise FileNotFoundError(f"not a directory: {p}")
    if any(p.glob("*.npz")):
        return p
    cands = sorted({q.parent for q in p.rglob("*.npz")})
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(f"{p}: {'no .npz shards below it' if not cands else 'several shard folders below it: ' + ', '.join(map(str, cands))}")


def resolve_window_sec(shard_dir: Path, window_sec: float | None) -> float:
    """window length in seconds: the folder's manifest (manifest.json or cohort_manifest.json) or the explicit argument; both must agree; neither is an error (no default)."""
    from_man = None
    for name in ("manifest.json", "cohort_manifest.json"):
        f = shard_dir / name
        if f.exists():
            m = json.loads(f.read_text())
            if "window_sec" in m:
                from_man = float(m["window_sec"]); break
    if window_sec is None and from_man is None:
        raise ValueError(f"{shard_dir}: no window_sec in a manifest.json / cohort_manifest.json and none passed explicitly (there is no default window length)")
    if window_sec is not None and from_man is not None and abs(float(window_sec) - from_man) > 1e-9:
        raise ValueError(f"{shard_dir}: explicit window_sec={window_sec} disagrees with the manifest's {from_man}")
    return float(window_sec if window_sec is not None else from_man)


def load_cohort_shards(path: str | Path, window_sec: float | None = None, *, with_layers: bool = False, patients: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """One dict per shard, time-sorted: id, ts, y, session, h_last (float32), h_layers (float32 [N, L, D] or None), window_sec, encoder_id, option_keys, path."""
    d = find_shard_dir(path)
    ws = resolve_window_sec(d, window_sec)
    out = []
    for f in sorted(d.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        ts_key = "timestamp_sec" if "timestamp_sec" in z.files else ("ts" if "ts" in z.files else None)
        if ts_key is None:
            raise KeyError(f"{f}: neither timestamp_sec nor ts")
        sid = str(z["subject_id"]) if "subject_id" in z.files else f.stem
        if patients is not None and sid not in patients:
            continue
        ts = np.asarray(z[ts_key], np.float64)
        o = np.argsort(ts, kind="stable")
        out.append({"id": sid, "ts": ts[o], "y": np.asarray(z["y"], np.int64)[o], "session": np.asarray(z["session_id"], np.int64)[o] if "session_id" in z.files else np.zeros(len(o), np.int64),
                    "h_last": np.asarray(z["h_last"], np.float32)[o], "h_layers": (np.asarray(z["h_layers"], np.float32)[o] if (with_layers and "h_layers" in z.files) else None),
                    "window_sec": ws, "encoder_id": str(z["encoder_id"]) if "encoder_id" in z.files else "", "option_keys": [str(x) for x in z["option_keys"].tolist()] if "option_keys" in z.files else [], "path": str(f)})
    if not out:
        raise FileNotFoundError(f"no shards loaded from {d}")
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# representation health (the spectral X-ray)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _erank(z: np.ndarray) -> float:
    z = z.astype(np.float64) - z.astype(np.float64).mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False) ** 2
    if not np.isfinite(s).all() or s.sum() <= 0:
        return float("nan")
    p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def representation_health(h: np.ndarray, max_rows: int = 20000) -> dict[str, float | bool]:
    """effective_rank_raw (exp entropy of the squared singular values of the centred h), effective_rank_z (the same after per-dimension z-scoring), relative_spread = mean(std) / (mean|mean| + 1e-9).
    Evenly spaced row subsample above `max_rows` (deterministic). collapsed = non-finite, or relative_spread <= 1e-2, or effective_rank_raw < 2 (the 18b health rule plus a rank floor)."""
    h = np.asarray(h)
    if len(h) > max_rows:
        h = h[np.linspace(0, len(h) - 1, max_rows).astype(np.int64)]
    h64 = h.astype(np.float64)
    finite = bool(np.isfinite(h64).all())
    er_raw = _erank(h64)
    er_z = _erank((h64 - h64.mean(0)) / (h64.std(0) + 1e-6))
    spread = float(h64.std(0).mean() / (np.abs(h64.mean(0)).mean() + 1e-9))
    return {"effective_rank_raw": er_raw, "effective_rank_z": er_z, "relative_spread": spread, "n_rows": int(len(h64)), "dim": int(h64.shape[1]), "collapsed": bool((not finite) or spread <= 1e-2 or not er_raw >= 2.0)}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# valid FROC, B4 watchdog, bootstrap
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


def seg_start(ts: np.ndarray) -> np.ndarray:
    new = np.r_[True, np.diff(ts) > GAP]
    return np.maximum.accumulate(np.where(new, np.arange(len(ts)), 0))


def watchdog_reference(main: np.ndarray, fb: np.ndarray, ts: np.ndarray, k: int) -> tuple[np.ndarray, int]:
    """the 06b loop, verbatim semantics (used only to verify watchdog_b4)"""
    out = np.zeros(len(ts), bool); alarms: list[float] = []; last = -1e18; fb_until = -1e18; alerts = 0
    for i in range(len(ts)):
        now = ts[i]
        if now < fb_until:
            p = fb[i]
        else:
            if fb_until > -1e17:
                alarms = []; fb_until = -1e18
            p = main[i]
        out[i] = p
        if p and now - last > 60.0:
            last = now
            if now >= fb_until:
                alarms.append(now)
                recent = [a for a in alarms if a > now - 3600.0]
                alarms = recent
                if len(recent) > k:
                    fb_until = now + 3600.0; alerts += 1
    return out, alerts


def watchdog_b4(main: np.ndarray, fb: np.ndarray, ts: np.ndarray, k: int = 2) -> tuple[np.ndarray, int]:
    """B4: an alarm is a positive window with no alarm in the previous 60 s; more than k alarms in the previous hour switches the stream to the fallback decisions `fb` for 60 minutes, then the history is cleared
    and the deployed head resumes. Strictly causal. Same output as watchdog_reference, but only the windows where main or fb is positive are visited."""
    main = np.asarray(main, bool); fb = np.asarray(fb, bool); ts = np.asarray(ts, np.float64)
    out = main.copy(); alarms: list[float] = []; last = -1e18; fb_until = -1e18; alerts = 0; spans: list[tuple[int, float]] = []
    for i in np.flatnonzero(main | fb):
        now = ts[i]
        if now < fb_until:
            p = fb[i]
        else:
            if fb_until > -1e17:
                alarms = []; fb_until = -1e18
            p = main[i]
        if p and now - last > 60.0:
            last = now
            if now >= fb_until:
                alarms.append(now)
                alarms = [a for a in alarms if a > now - 3600.0]
                if len(alarms) > k:
                    fb_until = now + 3600.0; alerts += 1; spans.append((int(i), fb_until))
    for i0, until in spans:
        j = int(np.searchsorted(ts, until, side="left"))
        out[i0 + 1 : j] = fb[i0 + 1 : j]
    return out, alerts


def stream(ts: np.ndarray, y: np.ndarray, window_sec: float, pid: str = "") -> dict[str, Any]:
    return {"ts": np.asarray(ts, np.float64), "y": np.asarray(y, np.int64), "ws": float(window_sec), "id": pid}


def froc_curves(streams: list[dict], scores: list[np.ndarray], *, fb_scores: list[np.ndarray] | None = None, k: int = 2, taus: np.ndarray = TAUS) -> dict[str, np.ndarray]:
    """per patient and tau: event sensitivity (nan if the stream has no event), FA/h, predicted-positive fraction. With fb_scores the decisions pass through the B4 watchdog (fallback = fb_scores > 0.5)."""
    P, T = len(streams), len(taus)
    sens = np.full((P, T), np.nan); fa = np.zeros((P, T)); ppf = np.zeros((P, T)); det = np.zeros((P, T)); nev = np.zeros(P); fal = np.zeros((P, T)); hrs = np.zeros(P); nwin = np.zeros(P); ppos = np.zeros((P, T)); nalert = np.zeros((P, T))
    for i, (s, sc) in enumerate(zip(streams, scores)):
        fb = None if fb_scores is None else (np.asarray(fb_scores[i]) > 0.5)
        for j, tau in enumerate(taus):
            pr = np.asarray(sc) > tau
            if fb is not None:
                pr, na = watchdog_b4(pr, fb, s["ts"], k); nalert[i, j] = na
            e = event_metrics(s["ts"], s["y"], pr.astype(int), window_sec=s["ws"], alarm_mode="repaged")
            sens[i, j], fa[i, j], ppf[i, j] = e.sensitivity, e.fa_per_hour, pr.mean()
            det[i, j], fal[i, j], ppos[i, j] = e.detected, e.false_alarms, pr.sum()
            if j == 0:
                nev[i], hrs[i], nwin[i] = e.n_events, e.hours, len(sc)
    return {"sens": sens, "fa": fa, "ppf": ppf, "det": det, "n_events": nev, "false_alarms": fal, "hours": hrs, "n_windows": nwin, "pos": ppos, "alerts": nalert, "ids": [s["id"] for s in streams]}


def _best_valid(S: np.ndarray, F: np.ndarray, Q: np.ndarray, budget: float) -> np.ndarray:
    ok = (Q <= PPF_MAX) & (F <= budget) & np.isfinite(S)
    v = np.where(ok, S, -np.inf).max(axis=-1)
    return np.where(ok.any(axis=-1), v, np.nan)


def froc_stat(c: dict[str, np.ndarray], idx: np.ndarray | None, budget: float) -> float:
    """valid-FROC sensitivity for the patients `idx` (default all): best mean sensitivity among points with mean predicted-positive fraction <= 5% and mean FA/h <= budget; nan if none (the 13/16 statistic)."""
    idx = np.arange(len(c["sens"])) if idx is None else idx
    sub = c["sens"][idx]
    s = np.nanmean(sub, axis=0) if np.isfinite(sub).any() else np.full(sub.shape[1], np.nan)
    return float(_best_valid(s, c["fa"][idx].mean(0), c["ppf"][idx].mean(0), budget))


def boot_weights(P: int, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """[n, P] resample multiplicities of a subject-level bootstrap"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, P, (n, P))
    return (idx[:, :, None] == np.arange(P)[None, None, :]).sum(1).astype(np.float64)


def _boot_stat(c: dict[str, np.ndarray], W: np.ndarray, budget: float) -> np.ndarray:
    sens = c["sens"]; fin = np.isfinite(sens); wsum = W @ fin.astype(np.float64)
    S = np.where(wsum > 0, (W @ np.nan_to_num(sens)) / np.maximum(wsum, 1e-12), np.nan)
    tot = W.sum(1, keepdims=True)
    return _best_valid(S, (W @ c["fa"]) / tot, (W @ c["ppf"]) / tot, budget)


def paired_froc_ci(ca: dict, cb: dict, budget: float, W: np.ndarray | None = None) -> dict[str, float]:
    """arm A minus arm B on the valid-FROC statistic, paired subject bootstrap; n_drop = resamples where either arm has no feasible point (their differences are undefined and excluded; reported, never hidden)"""
    P = len(ca["sens"]); W = boot_weights(P) if W is None else W
    a, b = froc_stat(ca, None, budget), froc_stat(cb, None, budget)
    d = _boot_stat(ca, W, budget) - _boot_stat(cb, W, budget); fin = np.isfinite(d)
    lo, hi = (np.percentile(d[fin], [2.5, 97.5]) if fin.any() else (np.nan, np.nan))
    return {"a": a, "b": b, "diff": a - b, "lo": float(lo), "hi": float(hi), "n_drop": int((~fin).sum()), "n_boot": int(len(d))}


def paired_subject_bootstrap(a: np.ndarray, b: np.ndarray, n_resamples: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float, int]:
    """mean of (a - b) over subjects with its 95% percentile CI over subject resamples, and the number of resamples dropped (all-nan draws). nan subjects are removed pairwise first."""
    d = np.asarray(a, float) - np.asarray(b, float); d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), n_resamples
    rng = np.random.default_rng(seed); m = rng.integers(0, len(d), (n_resamples, len(d))); means = d[m].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), 0


def fmt_ci(t: Sequence[float], nd: int = 3) -> str:
    return f"{t[0]:+.{nd}f} [{t[1]:+.{nd}f}, {t[2]:+.{nd}f}]"


def froc_rows(arms: dict[str, dict], base: str, budgets: Sequence[float] = BUDGETS) -> list[str]:
    """markdown rows: arm | value at each budget | diff vs base [paired 95% CI] (| conditional drops) for every budget"""
    W = boot_weights(len(arms[base]["sens"]))
    rows = []
    for name, c in arms.items():
        cells = []
        for b in budgets:
            if name == base:
                cells.append(f"{froc_stat(c, None, b):.3f}")
            else:
                r = paired_froc_ci(c, arms[base], b, W)
                cells.append(f"{r['a']:.3f} ({r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]; drop {r['n_drop']})")
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return rows


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
# the 06a pipeline: LOSO reference fit, anchored patch, certification
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


@dataclass
class Ctx:
    mu: np.ndarray
    sd: np.ndarray
    glob: GlobalHead
    anchor: AnchorStats
    n_ref: int


def build_loso_ctx(P: Sequence[dict], i: int, *, ref_stride: int = 1, key: str = "X", cache: Path | None = None, n_classes: int = 2) -> Ctx:
    """reference = every OTHER shard (06a: keep every rare-class row and every ref_stride-th row), per-dimension z-score from it, global head M0 and C_anchor on the z-scored reference.
    `P[j][key]` is the time-sorted float32 feature matrix of shard j; `P[j]['y']` its labels."""
    f = None if cache is None else cache / f"{P[i]['id']}.npz"
    if f is not None and f.exists():
        z = np.load(f)
        return Ctx(z["mu"], z["sd"], GlobalHead(weight=z["W"], bias=z["b"], temperature=float(z["T"]), n_classes=int(z["W"].shape[0])), AnchorStats(covariance=z["cov"], n_rows=int(z["n"])), int(z["n"]))
    others = [j for j in range(len(P)) if j != i]
    keeps = {j: ((P[j]["y"] == 1) if n_classes == 2 else np.zeros(len(P[j]["y"]), bool)) | (np.arange(len(P[j]["y"])) % ref_stride == 0) for j in others}
    y_ref = np.concatenate([P[j]["y"][keeps[j]] for j in others])
    ref = np.concatenate([P[j][key][keeps[j]] for j in others])
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    ref -= mu; ref /= sd
    glob = fit_global_head(ref, y_ref, n_classes)
    anchor = compute_anchor_stats(ref)
    n = len(ref); del ref
    ctx = Ctx(mu, sd, glob, anchor, n)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, mu=mu, sd=sd, W=glob.weight, b=glob.bias, T=np.asarray(glob.temperature), cov=anchor.covariance, n=np.asarray(n))
    return ctx


def patient_split(p: dict):
    """the CHB-MIT events protocol of 06a (fit through event 1, select through 2, certify through 3, test after; >= 4 events, events closer than 300 s merged); returns None for a SkipSubject"""
    try:
        return split_subject("events", p["ts"], p["y"], np.zeros(len(p["y"]), int), 1, None)
    except SkipSubject:
        return None


def skip_reason(p: dict) -> str:
    try:
        split_subject("events", p["ts"], p["y"], np.zeros(len(p["y"]), int), 1, None); return ""
    except SkipSubject as e:
        return str(e)


def fit_m3(ctx: Ctx, X: np.ndarray, y: np.ndarray, sp, *, policy: CertificationPolicy = POLICY) -> dict[str, Any]:
    """06a, single-window features, exactly: M0 (global head), M1 (naive probe), M2 (anchored patch, hyperparameters on `select`), gate on `certify`, M3 = patch if certified else M0. Returns seizure-class
    probabilities for the select / certify / test slices plus the gate flag. `X` is the RAW target feature matrix (z-scored here with the reference mu, sd)."""
    Z = (X - ctx.mu) / ctx.sd
    g = ctx.glob
    s_fit, s_sel, s_cer, s_tst = (g.logits(Z[ix]) for ix in (sp.fit, sp.select, sp.certify, sp.test))
    p0 = {k: g.predict_proba(Z[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
    m1 = fit_naive_probe(s_fit, Z[sp.fit], y[sp.fit], 2)
    p1 = {"sel": m1.predict_proba(s_sel, Z[sp.select]), "tst": m1.predict_proba(s_tst, Z[sp.test])}
    m2 = fit_anchored_patch(s_fit, Z[sp.fit], y[sp.fit], 2, anchor=ctx.anchor, s_base_val=s_sel, h_val=Z[sp.select], y_val=y[sp.select], critical_classes=(1,))
    p2 = {"sel": m2.predict_proba(s_sel, Z[sp.select]), "cer": m2.predict_proba(s_cer, Z[sp.certify]), "tst": m2.predict_proba(s_tst, Z[sp.test])}
    cert = certify_patch(p0["cer"], p2["cer"], y[sp.certify], 2, OPTION_KEYS, policy)
    p3 = p2 if cert.passed else p0
    out = {"gate": int(cert.passed), "patch": m2, "Z": Z, "s": {"fit": s_fit, "sel": s_sel, "cer": s_cer, "tst": s_tst}}
    for head, pp in (("m0", p0), ("m1", p1), ("m3", p3)):
        for sl in ("sel", "tst"):
            out[f"{head}_{sl}"] = pp[sl][:, 1].astype(np.float32)
    out["m0_cer"] = p0["cer"][:, 1].astype(np.float32)
    return out


def slice_streams(p: dict, sp, sl: str) -> dict[str, Any]:
    ix = {"sel": sp.select, "tst": sp.test, "cer": sp.certify, "fit": sp.fit}[sl]
    return stream(p["ts"][ix], p["y"][ix], p["window_sec"], p["id"])


def pooled_stat(c: dict[str, np.ndarray], budget: float) -> float:
    """pooled valid-FROC sensitivity (the 13 / 15d `select` statistic): pooled detections / events, pooled false alarms / hours, pooled predicted-positive fraction <= 5%; nan if no feasible point"""
    sens = c["det"].sum(0) / max(float(c["n_events"].sum()), 1.0); fah = c["false_alarms"].sum(0) / max(float(c["hours"].sum()), 1e-9); ppf = c["pos"].sum(0) / max(float(c["n_windows"].sum()), 1.0)
    return float(_best_valid(sens, fah, ppf, budget))


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """gate.evaluate_metrics' macro-F1 (classes without support are skipped)"""
    f1s = []
    for c in range(n_classes):
        sup = int(np.sum(y == c))
        if sup == 0:
            continue
        tp = int(np.sum((y == c) & (pred == c))); fp = int(np.sum((y != c) & (pred == c))); rec = tp / sup; prec = tp / (tp + fp) if tp + fp else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def sleep_split(p: dict, calib_minutes: float | None = None):
    try:
        return split_subject("session", p["ts"], p["y"], p["session"], 1, calib_minutes)
    except SkipSubject:
        return None


def fit_m3_multi(ctx: Ctx, X: np.ndarray, y: np.ndarray, sp, option_keys: Sequence[str], *, crit: tuple[int, ...] = (1,)) -> dict[str, Any]:
    """02_run_benchmark's M0 / M2 / M3 for any number of classes (Sleep-EDF: 5): returns class probabilities on the select / certify / test slices for M0 and M3, and the gate flag"""
    nc = len(option_keys); Z = (X - ctx.mu) / ctx.sd; g = ctx.glob
    s = {k: g.logits(Z[ix]) for k, ix in (("fit", sp.fit), ("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
    p0 = {k: g.predict_proba(Z[ix]) for k, ix in (("sel", sp.select), ("cer", sp.certify), ("tst", sp.test))}
    m2 = fit_anchored_patch(s["fit"], Z[sp.fit], y[sp.fit], nc, anchor=ctx.anchor, s_base_val=s["sel"], h_val=Z[sp.select], y_val=y[sp.select], critical_classes=crit)
    p2 = {"cer": m2.predict_proba(s["cer"], Z[sp.certify]), "tst": m2.predict_proba(s["tst"], Z[sp.test])}
    pol = CertificationPolicy(min_macro_f1_gain=0.0, max_general_class_recall_drop=0.03, max_critical_class_recall_drop=0.01, critical_classes=crit, min_support_to_gate=3)
    cert = certify_patch(p0["cer"], p2["cer"], y[sp.certify], nc, list(option_keys), pol)
    return {"gate": int(cert.passed), "p0_tst": p0["tst"], "p3_tst": p2["tst"] if cert.passed else p0["tst"], "Z": Z, "s": s}


def _runs60(ts: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    pos = np.where(y == 1)[0]; out = []
    if len(pos):
        a = 0
        for i in range(1, len(pos) + 1):
            if i == len(pos) or ts[pos[i]] - ts[pos[i - 1]] > 60.0:
                out.append(pos[a:i]); a = i
    return out


def event_auroc(ts: np.ndarray, y: np.ndarray, p: np.ndarray) -> float:
    """17_siena_eval's event AUROC: one positive per seizure event (its maximum score; events = positive windows closer than 60 s), one negative per 60 s block of non-seizure windows (its maximum score)"""
    from scipy.stats import rankdata
    pos = np.array([p[ix].max() for ix in _runs60(ts, y)]); neg_idx = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg_idx) == 0:
        return float("nan")
    blk = np.floor(ts[neg_idx] / 60.0).astype(np.int64); neg = np.array([p[neg_idx[blk == b]].max() for b in np.unique(blk)])
    r = rankdata(np.concatenate([pos, neg])); return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def window_auroc(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import rankdata
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
