#!/usr/bin/env python3
"""Day 2 CPU benchmark runner: M0 (Global), M1 (Naive Probe), M2 (Anchored Balanced),
M2b (Multi-Layer h), M3 (Certified Fail-Closed Gate), and M4 (Online Conformal ACI).

Strictly enforces:
  - Leave-one-subject-out (or K-fold subject-level) global head
  - Forward-in-time patient calibration -> check -> test splits with >= 60s guard gap
  - Subject-level paired bootstrap 95% CIs (10,000 resamples across subjects, NEVER windows)
  - Fail-closed safetensors round-trip verification via `read_patch`

Quick CPU smoke test (no GPU or datasets required):
  python scripts/02_run_benchmark.py --synthetic-smoke --out-dir results/smoke

Real cohort run:
  python scripts/02_run_benchmark.py --embeddings-dir data/embeddings/universal-brain/sleep-edf --out-dir results/ub_sleep_edf
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from steadystate import (
    AdaptiveConformalRiskController,
    MondrianConformalRiskController,
    CertificationPolicy,
    Refused,
    certify_patch,
    compute_anchor_stats,
    evaluate_metrics,
    fit_anchored_patch,
    fit_global_head,
    fit_naive_probe,
    fit_standalone_probe,
    read_patch,
    save_patch_safetensors,
)
from steadystate.events import event_metrics, seizure_handling
from steadystate.splits import SkipSubject, split_subject


@dataclass
class SubjectShard:
    subject_id: str
    h_last: np.ndarray
    h_layers: np.ndarray  # [N, L, Db] raw pooled blocks, deepest first
    y: np.ndarray
    session_id: np.ndarray
    timestamp_sec: np.ndarray
    option_keys: list[str]
    encoder_id: str
    encoder_sha256: str


def load_cohort(embeddings_dir: Path) -> tuple[list[SubjectShard], dict[str, Any]]:
    manifest_path = embeddings_dir / "cohort_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    shards: list[SubjectShard] = []
    for npz_path in sorted(embeddings_dir.glob("*.npz")):
        d = np.load(npz_path, allow_pickle=False)
        shards.append(
            SubjectShard(
                subject_id=str(d["subject_id"]),
                h_last=d["h_last"].astype(np.float64),
                h_layers=d["h_layers"].astype(np.float64) if "h_layers" in d else _no_layers(npz_path),
                y=d["y"].astype(np.int64),
                session_id=d["session_id"].astype(np.int64),
                timestamp_sec=d["timestamp_sec"].astype(np.float64),
                option_keys=[str(x) for x in d["option_keys"].tolist()],
                encoder_id=str(d["encoder_id"]),
                encoder_sha256=str(d["encoder_sha256"]),
            )
        )
    if not shards:
        raise FileNotFoundError(f"No .npz shards found in {embeddings_dir}")
    return shards, manifest


def _no_layers(path: Path) -> np.ndarray:
    raise SystemExit(f"{path} has no h_layers: it was written by an older extractor (the multi-layer vector was normalised before it was saved). Re-extract with the current scripts/01_extract_embeddings.py.")


def make_synthetic_cohort(n_subjects: int = 24, n_per_subject: int = 900, dim: int = 128, seed: int = 7) -> tuple[list[SubjectShard], dict[str, Any]]:
    """Generate a realistic rare-event (3% minority class) + cross-session drift cohort for fast CPU smoke testing."""
    rng = np.random.default_rng(seed)
    n_classes = 2
    option_keys = ["baseline", "rare_event"]
    # Shared true class centroids + orthogonal nuisance directions
    mu_global = rng.normal(0.0, 1.0, size=(n_classes, dim))
    mu_global[1] = mu_global[0] + 1.4 * rng.normal(0.0, 1.0, size=(dim,))
    mu_global /= np.linalg.norm(mu_global, axis=-1, keepdims=True)

    shards: list[SubjectShard] = []
    for s in range(n_subjects):
        # Per-subject electrode offset + continuous session drift
        subj_shift = rng.normal(0.0, 0.45, size=(dim,))
        drift_dir = rng.normal(0.0, 0.65, size=(dim,))
        y = (rng.random(n_per_subject) < 0.05).astype(np.int64)
        # Ensure calibration prefix has at least 4 rare events
        y[rng.choice(np.arange(0, 220), size=5, replace=False)] = 1
        y[rng.choice(np.arange(240, 340), size=4, replace=False)] = 1

        ts = np.arange(n_per_subject, dtype=np.float64) * 8.0
        sess = (np.arange(n_per_subject) >= 350).astype(np.int64)
        drift_scale = np.linspace(0.0, 1.0, n_per_subject)[:, None]

        h_last = mu_global[y] + subj_shift + drift_scale * drift_dir + rng.normal(0.0, 0.55, size=(n_per_subject, dim))
        # Multi-layer adds a complementary early-layer feature slightly less affected by drift
        h_early = 0.8 * mu_global[y] + 0.3 * subj_shift + rng.normal(0.0, 0.50, size=(n_per_subject, dim))
        h_layers = np.stack([h_last, h_early], axis=1)

        shards.append(
            SubjectShard(
                subject_id=f"synth-{s:02d}",
                h_last=h_last,
                h_layers=h_layers,
                y=y,
                session_id=sess,
                timestamp_sec=ts,
                option_keys=option_keys,
                encoder_id="synthetic://smoke-encoder",
                encoder_sha256="0" * 64,
            )
        )
    manifest = {
        "dataset": "synthetic-rare-event",
        "encoder": "synthetic",
        "option_keys": option_keys,
        "critical_classes": [1],
    }
    return shards, manifest


def paired_bootstrap_ci(deltas: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> dict[str, float]:
    """Subject-level paired bootstrap 95% CI."""
    arr = np.asarray(deltas, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "n": int(len(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full M0-M4 certified head-patch EEG benchmark.")
    parser.add_argument("--embeddings-dir", type=Path, default=None)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/run"))
    parser.add_argument("--dump-probs", action="store_true", help="save per-subject probabilities (global head and M3 head on certify/test, plus the global head's seizure-class scores on the other subjects) for offline conformal experiments")
    parser.add_argument("--alpha", type=float, default=0.05, help="Target online conformal miscoverage rate")
    parser.add_argument("--gamma", type=float, default=0.01, help="Online ACI step size")
    parser.add_argument("--no-standardize", action="store_true", help="skip the reference-cohort per-dimension z-score (raw encoder outputs carry a few huge constant dimensions that swamp the L2-normalised vector: LaBraM block outputs gave multi-layer accuracy 0.42 raw against 0.72 standardized)")
    parser.add_argument("--protocol", choices=["auto", "fraction", "session", "events", "prefix"], default="auto", help="auto: sleep-edf -> session, chb-mit -> events, bcic-iv-2a -> prefix, otherwise fraction")
    parser.add_argument("--calib-minutes", type=float, default=None, help="session protocol: minutes of night 1 to fit on (a calibration-budget sweep); omit for the first 70%% of night 1")
    args = parser.parse_args()

    if args.synthetic_smoke:
        shards, manifest = make_synthetic_cohort()
    else:
        if args.embeddings_dir is None:
            parser.error("Provide --embeddings-dir or --synthetic-smoke")
        shards, manifest = load_cohort(args.embeddings_dir)

    option_keys = shards[0].option_keys
    n_classes = len(option_keys)
    critical_classes = tuple(int(c) for c in manifest.get("critical_classes", [1] if n_classes == 2 else []))
    crit_idx = critical_classes[0] if critical_classes else None  # no critical class (BCIC-IV-2a): no critical-class metric is reported, rather than a made-up one
    dataset_name = str(manifest.get("dataset", "unknown"))
    protocol = args.protocol if args.protocol != "auto" else {"sleep-edf": "session", "chb-mit": "events", "bcic-iv-2a": "prefix"}.get(dataset_name, "fraction")
    crit_for_split = critical_classes[0] if critical_classes else None

    out_dir: Path = args.out_dir
    patch_dir = out_dir / "patches"
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_dir.mkdir(parents=True, exist_ok=True)

    policy = CertificationPolicy(
        min_macro_f1_gain=0.0,
        max_general_class_recall_drop=0.03,
        max_critical_class_recall_drop=0.01,
        critical_classes=critical_classes,
        min_support_to_gate=3,
    )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    drift_example: dict[str, np.ndarray] | None = None

    for i, target in enumerate(shards):
        others = [s for j, s in enumerate(shards) if j != i]
        h_ref_last = np.concatenate([s.h_last for s in others], axis=0)
        l_ref = np.concatenate([s.h_layers for s in others], axis=0)
        y_ref = np.concatenate([s.y for s in others], axis=0)

        try:
            sp = split_subject(protocol, target.timestamp_sec, target.y, target.session_id, crit_for_split, args.calib_minutes)
        except SkipSubject as why:
            skipped.append({"subject_id": target.subject_id, "reason": str(why)})
            print(f"[skip] {target.subject_id}: {why}")
            continue
        fit_idx, sel_idx, cer_idx, test_idx = sp.fit, sp.select, sp.certify, sp.test
        # features: h_last and every tapped layer go through the SAME pipeline. Standardized (default): per-dimension z-score from the OTHER subjects only (never the target), applied to the references and the target. Then the
        # layers are L2-normalised block by block and concatenated (divided by sqrt(L)); the solver L2-normalises h_last itself.
        if not args.no_standardize:
            mu_l, sd_l = h_ref_last.mean(0), h_ref_last.std(0) + 1e-6
            mu_b, sd_b = l_ref.mean(0), l_ref.std(0) + 1e-6
            h_ref_last = (h_ref_last - mu_l) / sd_l
            tgt_last = (target.h_last - mu_l) / sd_l
            l_ref = (l_ref - mu_b) / sd_b
            tgt_layers = (target.h_layers - mu_b) / sd_b
        else:
            tgt_last, tgt_layers = target.h_last, target.h_layers

        def join_layers(x: np.ndarray) -> np.ndarray:
            x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
            return (x / np.sqrt(x.shape[1])).reshape(len(x), -1)

        h_ref_multi = join_layers(l_ref)
        target = replace(target, h_last=tgt_last, h_layers=tgt_layers)
        t_multi = join_layers(tgt_layers)

        # M0: Global leave-one-subject-out head + anchor covariance
        global_last = fit_global_head(h_ref_last, y_ref, n_classes)
        anchor_last = compute_anchor_stats(h_ref_last)

        global_multi = fit_global_head(h_ref_multi, y_ref, n_classes)
        anchor_multi = compute_anchor_stats(h_ref_multi)

        s_fit = global_last.logits(target.h_last[fit_idx])
        s_sel = global_last.logits(target.h_last[sel_idx])
        s_cer = global_last.logits(target.h_last[cer_idx])
        s_tst = global_last.logits(target.h_last[test_idx])

        p0_cer = global_last.predict_proba(target.h_last[cer_idx])
        p0_tst = global_last.predict_proba(target.h_last[test_idx])
        m0_tst = evaluate_metrics(p0_tst, target.y[test_idx], n_classes)

        # M1: Naive unweighted per-patient probe
        patch_m1 = fit_naive_probe(s_fit, target.h_last[fit_idx], target.y[fit_idx], n_classes)
        p1_tst = patch_m1.predict_proba(s_tst, target.h_last[test_idx])
        m1_tst = evaluate_metrics(p1_tst, target.y[test_idx], n_classes)

        # M2: LP Anchored Class-Balanced Head Patch (last layer)
        patch_m2 = fit_anchored_patch(
            s_fit,
            target.h_last[fit_idx],
            target.y[fit_idx],
            n_classes,
            anchor=anchor_last,
            s_base_val=s_sel,
            h_val=target.h_last[sel_idx],
            y_val=target.y[sel_idx],
            critical_classes=critical_classes,
        )
        p2_cer = patch_m2.predict_proba(s_cer, target.h_last[cer_idx])
        p2_tst = patch_m2.predict_proba(s_tst, target.h_last[test_idx])
        m2_tst = evaluate_metrics(p2_tst, target.y[test_idx], n_classes)

        p0m_tst = global_multi.predict_proba(t_multi[test_idx])
        m0m_tst = evaluate_metrics(p0m_tst, target.y[test_idx], n_classes)

        # M1s: the probe encoder benchmarks use: unweighted, on the patient's calibration data alone
        patch_m1s = fit_standalone_probe(target.h_last[fit_idx], target.y[fit_idx], n_classes)
        p1s_tst = patch_m1s.predict_proba(s_tst, target.h_last[test_idx])
        m1s_tst = evaluate_metrics(p1s_tst, target.y[test_idx], n_classes)

        # M2b: Multi-layer h fusion ([h[-1], h[-4], h[-8]])
        s_fit_m = global_multi.logits(t_multi[fit_idx])
        s_sel_m = global_multi.logits(t_multi[sel_idx])
        s_tst_m = global_multi.logits(t_multi[test_idx])
        patch_m2b = fit_anchored_patch(
            s_fit_m,
            t_multi[fit_idx],
            target.y[fit_idx],
            n_classes,
            anchor=anchor_multi,
            s_base_val=s_sel_m,
            h_val=t_multi[sel_idx],
            y_val=target.y[sel_idx],
            critical_classes=critical_classes,
        )
        p2b_tst = patch_m2b.predict_proba(s_tst_m, t_multi[test_idx])
        m2b_tst = evaluate_metrics(p2b_tst, target.y[test_idx], n_classes)

        # M3: Fail-Closed Certification Gate + metadata-verified safetensors loading
        # the gate reads the certify slice, which neither the fit nor the solver's hyperparameter selection ever saw
        cert = certify_patch(p0_cer, p2_cer, target.y[cer_idx], n_classes, option_keys, policy)
        sf_path = patch_dir / f"{target.subject_id}.safetensors"
        save_patch_safetensors(
            sf_path,
            patch_m2,
            cert,
            encoder_id=target.encoder_id,
            encoder_sha256=target.encoder_sha256,
            option_keys=option_keys,
            subject_id=target.subject_id,
            dataset=dataset_name,
        )
        patch_bytes = sf_path.stat().st_size

        # Verify fail-closed loader behavior on every single subject
        if cert.passed:
            loaded = read_patch(
                sf_path,
                expected_encoder_id=target.encoder_id,
                expected_encoder_sha256=target.encoder_sha256,
                expected_hidden_size=target.h_last.shape[1],
                expected_option_keys=option_keys,
            )
            p3_cer = loaded.predict_proba(s_cer, target.h_last[cer_idx])
            p3_tst = loaded.predict_proba(s_tst, target.h_last[test_idx])
        else:
            # Confirm loader refuses uncertified artifact
            refused_ok = False
            try:
                read_patch(sf_path)
            except Refused:
                refused_ok = True
            if not refused_ok:
                raise RuntimeError("FAIL-CLOSED VIOLATION: read_patch loaded an uncertified artifact!")
            p3_cer = p0_cer
            p3_tst = p0_tst
        m3_tst = evaluate_metrics(p3_tst, target.y[test_idx], n_classes)

        # M4: Online Adaptive Conformal Risk Control (ACI) on chronological test stream
        aci = AdaptiveConformalRiskController(alpha_target=args.alpha, gamma=args.gamma)
        aci.calibrate(p3_cer, target.y[cer_idx])
        conf = aci.evaluate_stream(p3_tst, target.y[test_idx], critical_classes=critical_classes)
        # the baseline online ACI must beat: static split conformal on the same certify slice, scored on the SAME set-miscoverage metric (calibration never updated from the stream)
        static = AdaptiveConformalRiskController(alpha_target=args.alpha, frozen=True)
        static.calibrate(p3_cer, target.y[cer_idx])
        conf_s = static.evaluate_stream(p3_tst, target.y[test_idx], critical_classes=critical_classes)

        if args.dump_probs:
            dump_dir = out_dir / "probs"
            dump_dir.mkdir(exist_ok=True)
            ref_p0 = global_last.predict_proba(h_ref_last)
            # strictly out-of-fold reference scores: the other subjects are split into 5 folds BY SUBJECT; each fold is scored by a global head fit on the remaining folds only (never on that fold's own subjects, never on the target)
            lens = np.array([len(s_.y) for s_ in others]); subj_of = np.repeat(np.arange(len(others)), lens); fold_of = (subj_of % 5)
            oof = np.zeros((len(y_ref), n_classes))
            for fo in range(5):
                tr, te = fold_of != fo, fold_of == fo
                oof[te] = fit_global_head(h_ref_last[tr], y_ref[tr], n_classes).predict_proba(h_ref_last[te])
            np.savez_compressed(dump_dir / f"{target.subject_id}.npz", p0_cer=p0_cer, p0_tst=p0_tst, p3_cer=p3_cer, p3_tst=p3_tst, y_cer=target.y[cer_idx], y_tst=target.y[test_idx], ts_tst=target.timestamp_sec[test_idx], gate_passed=np.asarray(int(cert.passed)),
                                ref_p0_scores_by_class=np.asarray([1.0 - ref_p0[y_ref == c, c] for c in range(n_classes)], dtype=object), ref_oof_scores_by_class=np.asarray([1.0 - oof[y_ref == c, c] for c in range(n_classes)], dtype=object), window_sec=np.asarray(float(manifest.get("window_sec", 8.0))))
        # ablation (not a replacement): class-conditional Mondrian conformal, online and static, on the same certify slice and test stream
        mond = MondrianConformalRiskController(n_classes, alpha_target=args.alpha, gamma=args.gamma)
        mond.calibrate(p3_cer, target.y[cer_idx])
        mond_counts = mond.calibration_counts()
        conf_m = mond.evaluate_stream(p3_tst, target.y[test_idx], critical_classes=critical_classes)
        monds = MondrianConformalRiskController(n_classes, alpha_target=args.alpha, frozen=True)
        monds.calibrate(p3_cer, target.y[cer_idx])
        conf_ms = monds.evaluate_stream(p3_tst, target.y[test_idx], critical_classes=critical_classes)

        # Save one clean chronological trace for Hero Chart 2
        if drift_example is None or len(target.y[test_idx]) > len(drift_example["raw_rolling_err"]):
            raw_err = (np.argmax(p0_tst, axis=-1) != target.y[test_idx]).astype(np.float64)
            csum = np.cumsum(np.insert(raw_err, 0, 0.0))
            raw_roll = np.array([(csum[t + 1] - csum[max(0, t + 1 - 100)]) / min(t + 1, 100) for t in range(len(raw_err))])
            drift_example = {
                "subject_id": np.asarray(target.subject_id),
                "timestamp_sec": target.timestamp_sec[test_idx] - target.timestamp_sec[test_idx[0]],
                "raw_rolling_err": raw_roll,
                "top1_rolling_err": raw_roll,  # M0's top-1 error: a different metric from the set miscoverage below, drawn only for scale
                "static_conformal_rolling_err": conf_s.rolling_error,
                "conformal_rolling_err": conf.rolling_error,
                "static_abstained": conf_s.abstained.astype(np.int8),
                "abstained": conf.abstained.astype(np.int8),
                "alpha_target": np.asarray(args.alpha),
            }

        def _crit(m) -> float:
            if crit_idx is None:
                return float("nan")
            v = m.per_class_recall[crit_idx]
            return float("nan") if v is None else float(v)

        extra: dict[str, Any] = {}
        # gate diagnostics: the exact reasons, and what the certify slice looked like (a one-seizure slice is noisy: its size is logged so a rejection can be read against it)
        extra["gate_reasons"] = " | ".join(cert.reasons)
        extra["cert_windows"] = int(len(cer_idx))
        if crit_idx is not None:
            non_crit = [c for c in range(n_classes) if c != crit_idx]
            def _rec(m, cls: int) -> float:
                v = m.per_class_recall[cls]
                return float("nan") if v is None else float(v)
            extra["cert_crit_support"] = int(cert.base_metrics.per_class_support[crit_idx])
            extra["cert_base_crit_recall"] = _rec(cert.base_metrics, crit_idx)
            extra["cert_patch_crit_recall"] = _rec(cert.patch_metrics, crit_idx)
            extra["cert_base_noncrit_recall"] = float(np.nanmean([_rec(cert.base_metrics, c) for c in non_crit]))
            extra["cert_patch_noncrit_recall"] = float(np.nanmean([_rec(cert.patch_metrics, c) for c in non_crit]))
            extra["cert_delta_macro_f1"] = float(cert.delta_macro_f1)
        if protocol == "events" and n_classes == 2 and crit_idx is not None:
            win = float(manifest.get("window_sec", 8.0))
            y_te, ts_te = target.y[test_idx], target.timestamp_sec[test_idx]
            for tag, probs in (("m0", p0_tst), ("m1", p1_tst), ("m1s", p1s_tst), ("m2", p2_tst), ("m3", p3_tst)):
                em = event_metrics(ts_te, y_te, (np.argmax(probs, axis=-1) == crit_idx).astype(int), window_sec=win)
                extra[f"{tag}_ev_sens"] = em.sensitivity
                extra[f"{tag}_fa_per_h"] = em.fa_per_hour
                extra[f"{tag}_alarms"] = em.n_alarms
            extra["test_hours"] = em.hours
            extra["test_events"] = em.n_events
            # ablation: a pre-registered gate stays the primary M3; here the same gate plus a certify-slice false-alarm-rate cap (never tuned on test)
            ts_cer, y_cer = target.timestamp_sec[cer_idx], target.y[cer_idx]
            cer_base = event_metrics(ts_cer, y_cer, (np.argmax(p0_cer, axis=-1) == crit_idx).astype(int), window_sec=win)
            cer_patch = event_metrics(ts_cer, y_cer, (np.argmax(p2_cer, axis=-1) == crit_idx).astype(int), window_sec=win)
            extra["cert_fa_per_h_base"] = cer_base.fa_per_hour
            extra["cert_fa_per_h_patch"] = cer_patch.fa_per_hour
            for cap_tag, cap in (("c1", 1.0), ("c2", 2.0)):
                ok = bool(cert.passed) and cer_patch.fa_per_hour <= cap
                pc = p3_tst if ok else p0_tst
                em = event_metrics(ts_te, y_te, (np.argmax(pc, axis=-1) == crit_idx).astype(int), window_sec=win)
                extra[f"m3{cap_tag}_pass"] = int(ok)
                extra[f"m3{cap_tag}_ev_sens"] = em.sensitivity
                extra[f"m3{cap_tag}_fa_per_h"] = em.fa_per_hour
                extra[f"m3{cap_tag}_macro_f1"] = evaluate_metrics(pc, y_te, n_classes).macro_f1
            em = event_metrics(ts_te, y_te, (np.argmax(p3_tst, axis=-1) == crit_idx).astype(int), window_sec=win)
            for tag, c in (("m4", conf), ("m4s", conf_s), ("mm4", conf_m), ("mm4s", conf_ms)):
                h = seizure_handling(y_te, c.covered, c.abstained, ts_te, crit=crit_idx)
                extra[f"{tag}_sz_handled"] = h["windows_handled"]
                extra[f"{tag}_sz_caught"] = h["windows_caught_singleton"]
                extra[f"{tag}_sz_flagged"] = h["windows_flagged_abstain"]
                extra[f"{tag}_sz_silent_miss"] = h["silent_miss_windows"]
                extra[f"{tag}_ev_handled"] = h["events_handled"]

        # ablation: strict-support gate = the primary gate AND >= policy.min_support_to_gate certify windows for EVERY class in the schema (not only the classes the patient's fit slice saw); otherwise fall back to the global head
        cert_support = [int(v) for v in cert.base_metrics.per_class_support]
        strict_ok = bool(cert.passed) and all(v >= policy.min_support_to_gate for v in cert_support)
        p3s_tst = p3_tst if strict_ok else p0_tst
        m3s_tst = evaluate_metrics(p3s_tst, target.y[test_idx], n_classes)
        extra["m3s_pass"] = int(strict_ok)
        extra["m3s_missing_classes"] = "|".join(option_keys[c] for c, v in enumerate(cert_support) if v < policy.min_support_to_gate)
        extra["m3s_acc"], extra["m3s_macro_f1"], extra["m3s_crit_recall"] = m3s_tst.accuracy, m3s_tst.macro_f1, _crit(m3s_tst)
        if protocol == "events" and n_classes == 2 and crit_idx is not None:
            em_s = event_metrics(target.timestamp_sec[test_idx], target.y[test_idx], (np.argmax(p3s_tst, axis=-1) == crit_idx).astype(int), window_sec=float(manifest.get("window_sec", 8.0)))
            extra["m3s_ev_sens"], extra["m3s_fa_per_h"] = em_s.sensitivity, em_s.fa_per_hour

        rows.append(
            {
                **extra,
                "subject_id": target.subject_id,
                "gate_passed": int(cert.passed),
                "fit_ms": round(patch_m2.fit_ms, 2),
                "patch_kb": round(patch_bytes / 1024.0, 2),
                "m0_acc": m0_tst.accuracy,
                "m0_macro_f1": m0_tst.macro_f1,
                "m0_crit_recall": _crit(m0_tst),
                "m1_acc": m1_tst.accuracy,
                "m1_macro_f1": m1_tst.macro_f1,
                "m1_crit_recall": _crit(m1_tst),
                "m2_acc": m2_tst.accuracy,
                "m2_macro_f1": m2_tst.macro_f1,
                "m2_crit_recall": _crit(m2_tst),
                "m1s_acc": m1s_tst.accuracy,
                "m1s_macro_f1": m1s_tst.macro_f1,
                "m1s_crit_recall": _crit(m1s_tst),
                "m0multi_acc": m0m_tst.accuracy,
                "m0multi_macro_f1": m0m_tst.macro_f1,
                "m0multi_crit_recall": _crit(m0m_tst),
                "m2b_macro_f1": m2b_tst.macro_f1,
                "m2b_crit_recall": _crit(m2b_tst),
                "m3_acc": m3_tst.accuracy,
                "m3_macro_f1": m3_tst.macro_f1,
                "m3_crit_recall": _crit(m3_tst),
                "m4_miscoverage": conf.empirical_miscoverage,
                "m4_selective_err": conf.selective_error_rate,
                "m4_abstention_rate": conf.abstention_rate,
                "m4_crit_miscov": float("nan") if conf.critical_class_miscoverage is None else conf.critical_class_miscoverage,
                "m4_top1_error": float(np.mean(np.argmax(p3_tst, axis=-1) != target.y[test_idx])),
                "m4s_miscoverage": conf_s.empirical_miscoverage,
                "m4s_selective_err": conf_s.selective_error_rate,
                "m4s_abstention_rate": conf_s.abstention_rate,
                "mm4_miscoverage": conf_m.empirical_miscoverage,
                "mm4_abstention_rate": conf_m.abstention_rate,
                "mm4_crit_miscov": float("nan") if conf_m.critical_class_miscoverage is None else conf_m.critical_class_miscoverage,
                "mm4s_miscoverage": conf_ms.empirical_miscoverage,
                "mm4s_abstention_rate": conf_ms.abstention_rate,
                "mm4s_crit_miscov": float("nan") if conf_ms.critical_class_miscoverage is None else conf_ms.critical_class_miscoverage,
                "mm4_min_class_cal_n": int(min(mond_counts)),
                "m4s_crit_miscov": float("nan") if conf_s.critical_class_miscoverage is None else conf_s.critical_class_miscoverage,
            }
        )

    if not rows:
        raise SystemExit(f"no subject could be split under protocol {protocol!r}: {skipped[:3]}")
    csv_path = out_dir / "per_subject.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval="nan")
        writer.writeheader()
        writer.writerows(rows)

    if drift_example is not None:
        np.savez_compressed(out_dir / "drift_trace.npz", **drift_example)

    def _col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rows], dtype=np.float64)

    def _has(k: str) -> bool:
        return all(k in r and r[k] == r[k] for r in rows)

    event_summary: dict[str, Any] = {}
    if _has("m3_ev_sens") or any("m3_ev_sens" in r for r in rows):
        for a, b in (("m3", "m0"), ("m1", "m0"), ("m1s", "m0"), ("m3", "m1"), ("m3", "m1s"), ("m2", "m1"), ("m3", "m2")):
            event_summary[f"delta_{a}_vs_{b}_event_sensitivity"] = paired_bootstrap_ci(_col(f"{a}_ev_sens") - _col(f"{b}_ev_sens"))
            event_summary[f"delta_{a}_vs_{b}_fa_per_hour"] = paired_bootstrap_ci(_col(f"{a}_fa_per_h") - _col(f"{b}_fa_per_h"))
        for tag in ("m0", "m1", "m1s", "m2", "m3"):
            event_summary[f"{tag}_event_sensitivity_mean"] = float(np.nanmean(_col(f"{tag}_ev_sens")))
            event_summary[f"{tag}_fa_per_hour_mean"] = float(np.nanmean(_col(f"{tag}_fa_per_h")))
        event_summary["test_hours_total"] = float(np.nansum(_col("test_hours")))
        event_summary["test_events_total"] = int(np.nansum(_col("test_events")))
        event_summary["m4_seizure_handling"] = {tag: {k: float(np.nanmean(_col(f"{tag}_{k}"))) for k in ("sz_handled", "sz_caught", "sz_flagged", "sz_silent_miss", "ev_handled")} for tag in ("m4", "m4s")}
    ablations: dict[str, Any] = {"mondrian_conformal": {tag: {"mean_set_miscoverage": float(np.nanmean(_col(f"{tag}_miscoverage"))), "mean_abstention_rate": float(np.nanmean(_col(f"{tag}_abstention_rate"))), "mean_critical_class_miscoverage": float(np.nanmean(_col(f"{tag}_crit_miscov")))} for tag in ("m4", "m4s", "mm4", "mm4s")}}
    ablations["mondrian_conformal"]["subjects_with_class_cal_n_below_20"] = int(np.sum(_col("mm4_min_class_cal_n") < 20))
    if all("m3c1_ev_sens" in r for r in rows):
        cap_out: dict[str, Any] = {}
        for t in ("c1", "c2"):
            cap_out[t] = {"pass_rate": float(np.nanmean(_col(f"m3{t}_pass"))), "event_sensitivity_mean": float(np.nanmean(_col(f"m3{t}_ev_sens"))), "fa_per_hour_mean": float(np.nanmean(_col(f"m3{t}_fa_per_h"))), "fa_per_hour_max": float(np.nanmax(_col(f"m3{t}_fa_per_h"))),
                          "delta_vs_primary_m3_event_sensitivity": paired_bootstrap_ci(_col(f"m3{t}_ev_sens") - _col("m3_ev_sens")), "delta_vs_primary_m3_fa_per_hour": paired_bootstrap_ci(_col(f"m3{t}_fa_per_h") - _col("m3_fa_per_h")),
                          "delta_vs_m0_event_sensitivity": paired_bootstrap_ci(_col(f"m3{t}_ev_sens") - _col("m0_ev_sens")), "delta_vs_m0_fa_per_hour": paired_bootstrap_ci(_col(f"m3{t}_fa_per_h") - _col("m0_fa_per_h"))}
        cap_out["primary"] = {"pass_rate": float(np.nanmean(_col("gate_passed"))), "event_sensitivity_mean": float(np.nanmean(_col("m3_ev_sens"))), "fa_per_hour_mean": float(np.nanmean(_col("m3_fa_per_h"))), "fa_per_hour_max": float(np.nanmax(_col("m3_fa_per_h")))}
        ablations["certify_fa_cap_gate"] = cap_out
    sp = {"pass_rate_primary": float(np.nanmean(_col("gate_passed"))), "pass_rate_strict": float(np.nanmean(_col("m3s_pass"))),
          "subjects_missing_any_class_in_certify": int(sum(1 for r in rows if r["m3s_missing_classes"])), "missing_class_counts": {k: sum(1 for r in rows if k in str(r["m3s_missing_classes"]).split("|")) for k in option_keys},
          "primary_passed_but_strict_rejected": int(sum(1 for r in rows if int(r["gate_passed"]) and not int(r["m3s_pass"]))),
          "macro_f1_mean": {"m0": float(np.nanmean(_col("m0_macro_f1"))), "m3_primary": float(np.nanmean(_col("m3_macro_f1"))), "m3_strict": float(np.nanmean(_col("m3s_macro_f1")))},
          "delta_strict_vs_m0_macro_f1": paired_bootstrap_ci(_col("m3s_macro_f1") - _col("m0_macro_f1")), "delta_strict_vs_primary_macro_f1": paired_bootstrap_ci(_col("m3s_macro_f1") - _col("m3_macro_f1")),
          "delta_strict_vs_m1_macro_f1": paired_bootstrap_ci(_col("m3s_macro_f1") - _col("m1_macro_f1"))}
    if crit_idx is not None:
        sp["delta_strict_vs_m0_crit_recall"] = paired_bootstrap_ci(_col("m3s_crit_recall") - _col("m0_crit_recall"))
        sp["delta_primary_vs_m0_crit_recall"] = paired_bootstrap_ci(_col("m3_crit_recall") - _col("m0_crit_recall"))
    if all("m3s_ev_sens" in r for r in rows):
        sp.update({"event_sensitivity_mean": {"m0": float(np.nanmean(_col("m0_ev_sens"))), "m3_primary": float(np.nanmean(_col("m3_ev_sens"))), "m3_strict": float(np.nanmean(_col("m3s_ev_sens")))},
                   "fa_per_hour_mean": {"m0": float(np.nanmean(_col("m0_fa_per_h"))), "m3_primary": float(np.nanmean(_col("m3_fa_per_h"))), "m3_strict": float(np.nanmean(_col("m3s_fa_per_h")))},
                   "delta_strict_vs_primary_event_sensitivity": paired_bootstrap_ci(_col("m3s_ev_sens") - _col("m3_ev_sens")), "delta_strict_vs_m0_event_sensitivity": paired_bootstrap_ci(_col("m3s_ev_sens") - _col("m0_ev_sens"))})
    ablations["strict_support_gate"] = sp
    gate_summary = {"passed": [r["subject_id"] for r in rows if int(r["gate_passed"])], "rejected": [{"subject_id": r["subject_id"], "reasons": r["gate_reasons"], **{k: r.get(k) for k in ("cert_windows", "cert_crit_support", "cert_base_crit_recall", "cert_patch_crit_recall", "cert_base_noncrit_recall", "cert_patch_noncrit_recall", "cert_delta_macro_f1") if k in r}} for r in rows if not int(r["gate_passed"])]}

    summary = {
        "dataset": dataset_name,
        "encoder": manifest.get("encoder", shards[0].encoder_id),
        "protocol": protocol,
        "standardized": not args.no_standardize,
        "calib_minutes": args.calib_minutes,
        "n_subjects": len(rows),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "critical_class": option_keys[crit_idx] if crit_idx is not None else None,
        "gate_pass_rate": float(np.nanmean(_col("gate_passed"))),
        "median_fit_ms": float(np.nanmedian(_col("fit_ms"))),
        "median_patch_kb": float(np.nanmedian(_col("patch_kb"))),
        "delta_m1_vs_m0_macro_f1": paired_bootstrap_ci(_col("m1_macro_f1") - _col("m0_macro_f1")),
        "delta_m1_vs_m0_crit_recall": paired_bootstrap_ci(_col("m1_crit_recall") - _col("m0_crit_recall")),
        "delta_m3_vs_m0_macro_f1": paired_bootstrap_ci(_col("m3_macro_f1") - _col("m0_macro_f1")),
        "delta_m3_vs_m0_crit_recall": paired_bootstrap_ci(_col("m3_crit_recall") - _col("m0_crit_recall")),
        "delta_m3_vs_m1_crit_recall": paired_bootstrap_ci(_col("m3_crit_recall") - _col("m1_crit_recall")),
        "delta_m1s_vs_m0_macro_f1": paired_bootstrap_ci(_col("m1s_macro_f1") - _col("m0_macro_f1")),
        "delta_m1s_vs_m0_crit_recall": paired_bootstrap_ci(_col("m1s_crit_recall") - _col("m0_crit_recall")),
        "delta_m3_vs_m1s_crit_recall": paired_bootstrap_ci(_col("m3_crit_recall") - _col("m1s_crit_recall")),
        # the multi-layer comparison split into its two parts: what the representation adds on its own (global heads), and what adaptation adds on top of each representation
        "delta_m0multi_vs_m0_macro_f1": paired_bootstrap_ci(_col("m0multi_macro_f1") - _col("m0_macro_f1")),
        "delta_m0multi_vs_m0_crit_recall": paired_bootstrap_ci(_col("m0multi_crit_recall") - _col("m0_crit_recall")),
        "delta_m2b_vs_m0multi_macro_f1": paired_bootstrap_ci(_col("m2b_macro_f1") - _col("m0multi_macro_f1")),
        "delta_m2_vs_m0_macro_f1": paired_bootstrap_ci(_col("m2_macro_f1") - _col("m0_macro_f1")),
        "delta_m2b_vs_m2_macro_f1": paired_bootstrap_ci(_col("m2b_macro_f1") - _col("m2_macro_f1")),
        "delta_m3_vs_m1_macro_f1": paired_bootstrap_ci(_col("m3_macro_f1") - _col("m1_macro_f1")),
        "delta_m3_vs_m1s_macro_f1": paired_bootstrap_ci(_col("m3_macro_f1") - _col("m1s_macro_f1")),
        **event_summary,
        "ablations": ablations,
        "gate": gate_summary,
        "m4_conformal": {
            "alpha_target": args.alpha,
            "online_aci": {"mean_set_miscoverage": float(np.nanmean(_col("m4_miscoverage"))), "mean_selective_err": float(np.nanmean(_col("m4_selective_err"))), "mean_abstention_rate": float(np.nanmean(_col("m4_abstention_rate")))},
            "static_split": {"mean_set_miscoverage": float(np.nanmean(_col("m4s_miscoverage"))), "mean_selective_err": float(np.nanmean(_col("m4s_selective_err"))), "mean_abstention_rate": float(np.nanmean(_col("m4s_abstention_rate")))},
            "mean_top1_error_of_certified_head": float(np.nanmean(_col("m4_top1_error"))),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
