"""The reference bundle: build, save, load (fail closed), standardize, adapt and guard."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.torch import load_file, save_file

from steadystate import CertificationPolicy, MondrianConformalRiskController, Refused, SteadyStateHead, read_patch

D, C = 24, 2
KEYS = ["background", "event"]


def cohort(seed: int = 0, n_subjects: int = 10, n_per: int = 300, rare: float = 0.05):
    """Imbalanced synthetic subjects with a per-subject offset in the raw (unstandardized) encoder output, which has two huge constant-scale dimensions."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1, size=(C, D))
    scale = np.ones(D)
    scale[:2] = 400.0
    hs, ys, ids = [], [], []
    for s in range(n_subjects):
        y = (rng.random(n_per) < rare).astype(np.int64)
        shift = rng.normal(0, 0.6, size=D)
        h = (mu[y] + shift + rng.normal(0, 0.8, size=(n_per, D))) * scale + 50.0
        hs.append(h)
        ys.append(y)
        ids += [f"s{s:02d}"] * n_per
    return np.concatenate(hs), np.concatenate(ys), np.array(ids)


@pytest.fixture(scope="module")
def head() -> SteadyStateHead:
    h, y, ids = cohort()
    return SteadyStateHead.fit_reference(
        h, y, ids, option_keys=KEYS, encoder_id="synthetic/encoder", encoder_sha256="0" * 64, task="synthetic-events",
        critical_classes=(1,), conformal={"class_alpha": {"1": 0.15}},
    )


def test_bundle_holds_the_reference_cohort_and_nothing_else(head: SteadyStateHead, tmp_path: Path) -> None:
    head.save_pretrained(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json", "model.safetensors"]
    names = set(load_file(str(tmp_path / "model.safetensors")))
    assert names == {"m0_weight", "m0_bias", "ref_mean", "ref_std", "c_anchor", "mondrian_warm_scores_0", "mondrian_warm_scores_1"}
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["schema_version"] == "steadystate-bundle/1" and cfg["h_norm"] == "zscore_l2"
    assert cfg["n_ref_subjects"] == 10 and cfg["n_ref_windows"] == 3000 and cfg["hidden_size"] == D
    assert head.warm_scores[1].shape == (250,) and ((head.warm_scores[1] >= 0) & (head.warm_scores[1] <= 1)).all()
    assert (np.diff(head.warm_scores[1]) >= 0).all()  # a quantile summary


def test_save_then_load_gives_the_same_head(head: SteadyStateHead, tmp_path: Path) -> None:
    head.save_pretrained(tmp_path)
    back = SteadyStateHead.from_pretrained(tmp_path)
    h, _, _ = cohort(seed=5, n_subjects=2)
    np.testing.assert_allclose(back.predict_proba(h), head.predict_proba(h), atol=1e-5)
    np.testing.assert_allclose(back.standardize(h), head.standardize(h), atol=1e-4 * np.abs(head.standardize(h)).max())
    assert back.config == head.config and set(back.warm_scores) == set(head.warm_scores)
    assert back.option_keys == KEYS and back.critical_classes == (1,)


def test_standardizing_matches_the_benchmark_formula(head: SteadyStateHead) -> None:
    h, _, _ = cohort(seed=3, n_subjects=1)
    np.testing.assert_allclose(head.standardize(h), (h - head.ref_mean) / head.ref_std)
    assert (head.ref_std >= 1e-6).all()
    with pytest.raises(ValueError, match="must be"):
        head.standardize(h[:, :-1])
    bad = h.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        head.standardize(bad)


def _rewrite(src: Path, dst: Path, tensors=None, config=None, drop=()) -> None:
    dst.mkdir(exist_ok=True)
    t = load_file(str(src / "model.safetensors"))
    for k in drop:
        t.pop(k)
    t.update(tensors or {})
    save_file(t, str(dst / "model.safetensors"))
    cfg = json.loads((src / "config.json").read_text())
    cfg.update(config or {})
    (dst / "config.json").write_text(json.dumps(cfg))


def test_loading_fails_closed(head: SteadyStateHead, tmp_path: Path) -> None:
    import torch
    good = tmp_path / "good"; head.save_pretrained(good)
    cases = {
        "a missing tensor": dict(drop=("ref_std",)),
        "a NaN weight": dict(tensors={"m0_weight": torch.full((C, D), float("nan"))}),
        "a wrong hidden size": dict(tensors={"ref_mean": torch.zeros(D + 1)}),
        "a wrong class count": dict(tensors={"m0_bias": torch.zeros(C + 1)}),
        "a zero spread": dict(tensors={"ref_std": torch.zeros(D)}),
        "a wrong anchor shape": dict(tensors={"c_anchor": torch.zeros(D, D + 1)}),
        "an unsupported schema": dict(config={"schema_version": "steadystate-bundle/9"}),
        "an unsupported normalization": dict(config={"h_norm": "l2"}),
        "a critical class that does not exist": dict(config={"critical_classes": [7]}),
        "a warm score outside [0, 1]": dict(tensors={"mondrian_warm_scores_1": torch.full((250,), 2.0)}),
    }
    for name, kw in cases.items():
        bad = tmp_path / name.replace(" ", "_")
        _rewrite(good, bad, **kw)
        with pytest.raises(Refused):
            SteadyStateHead.from_pretrained(bad)
    with pytest.raises(Refused):
        SteadyStateHead.from_pretrained(tmp_path)  # no files there
    broken = tmp_path / "broken"; broken.mkdir()
    (broken / "config.json").write_text("{not json"); (broken / "model.safetensors").write_bytes(b"nope")
    with pytest.raises(Refused):
        SteadyStateHead.from_pretrained(broken)


def test_from_pretrained_reads_a_subfolder_and_the_hub(head: SteadyStateHead, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    head.save_pretrained(tmp_path / "task-a")
    assert SteadyStateHead.from_pretrained(tmp_path, subfolder="task-a").option_keys == KEYS
    asked = []
    import huggingface_hub

    def fake(repo_id, filename, subfolder=None, revision=None, **_):
        asked.append((repo_id, filename, subfolder, revision))
        return str(tmp_path / subfolder / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    got = SteadyStateHead.from_pretrained("org/not-a-local-path", subfolder="task-a", revision="v1")
    assert got.option_keys == KEYS
    assert asked == [("org/not-a-local-path", "config.json", "task-a", "v1"), ("org/not-a-local-path", "model.safetensors", "task-a", "v1")]


def test_adapt_certifies_and_the_written_patch_reproduces_it(head: SteadyStateHead, tmp_path: Path) -> None:
    h, y, _ = cohort(seed=77, n_subjects=1, n_per=1200, rare=0.06)  # a new subject, in time order
    n = len(y)
    fit, cert = slice(0, n // 2), slice(n // 2 + 20, n)
    out = tmp_path / "patch.safetensors"
    patch, result = head.adapt(h[fit], y[fit], h[cert], y[cert], out_path=out, subject_id="new")
    assert result.base_metrics is not None and out.exists()
    assert result.passed, result.reasons  # a subject that shifted the encoder's output, with a patch that helps: this seed is chosen so the gate passes
    loaded = read_patch(out, expected_encoder_id="synthetic/encoder", expected_hidden_size=D, expected_option_keys=KEYS)
    assert loaded.manifest["hNorm"] == "zscore_l2" and loaded.manifest["schemaVersion"] == "decision-head-patch/2"
    # the loaded patch is given RAW h and standardizes it with the stats inside the file: same numbers as the in-memory patch on standardized h
    want = patch.predict_proba(head.logits(h[cert]), head.standardize(h[cert]))
    np.testing.assert_allclose(loaded.predict_proba(head.logits(h[cert]), h[cert]), want, atol=1e-4)


def test_a_patch_that_fails_its_gate_is_written_but_never_read(head: SteadyStateHead, tmp_path: Path) -> None:
    h, y, _ = cohort(seed=78, n_subjects=1, n_per=600, rare=0.06)
    # an impossible bar: the patch must gain 0.9 macro-F1 over M0
    strict = CertificationPolicy(min_macro_f1_gain=0.9, critical_classes=(1,))
    _, result = head.adapt(h[:300], y[:300], h[320:], y[320:], policy=strict, out_path=tmp_path / "p.safetensors")
    assert not result.passed and result.reasons
    with pytest.raises(Refused, match="did not pass"):
        read_patch(tmp_path / "p.safetensors")


def test_make_conformal_seeds_the_class_conditional_controller(head: SteadyStateHead) -> None:
    ctrl = head.make_conformal(mondrian=True)
    assert isinstance(ctrl, MondrianConformalRiskController)
    # a rare class with only 3 certify windows is not always abstained on, because the bundle seeded it with out-of-fold reference scores
    assert ctrl.calibration_counts() == [250, 250]
    p = np.array([[0.97, 0.03]] * 40 + [[0.2, 0.8]] * 3)
    y = np.array([0] * 40 + [1] * 3)
    ctrl.calibrate(p, y)
    sets = [ctrl.predict_set(row)[1] for row in p]
    assert np.mean(sets) < 0.5
    assert ctrl._ctarget[1] == 0.15  # the bundle's per-class level; the other class keeps alpha_target
    assert ctrl._ctarget[0] == 0.05
    cold = MondrianConformalRiskController(C, alpha_target=0.05, gamma=0.01); cold.calibrate(p, y)
    assert np.mean([cold.predict_set(row)[1] for row in p]) > np.mean(sets)  # cold: the 3-window class is always in the set
    marginal = head.make_conformal()
    assert type(marginal).__name__ == "AdaptiveConformalRiskController"


def test_a_skipped_fold_leaves_no_placeholder_warm_scores() -> None:
    """One subject means the single fold has no training rows: nothing is scored, so the bundle carries no warm start (not a vector of 1.0s)."""
    h, y, ids = cohort(seed=3, n_subjects=1, n_per=400, rare=0.2)
    one = SteadyStateHead.fit_reference(h, y, ids, option_keys=KEYS, encoder_id="e", encoder_sha256="0" * 64, task="t", critical_classes=(1,))
    assert one.warm_scores == {}
    # with enough subjects every class that has rows gets a warm start whose scores are real probabilities, not the 1.0 placeholder
    h, y, ids = cohort(seed=3, n_subjects=6, n_per=400, rare=0.2)
    many = SteadyStateHead.fit_reference(h, y, ids, option_keys=KEYS, encoder_id="e", encoder_sha256="0" * 64, task="t", critical_classes=(1,))
    assert set(many.warm_scores) == {0, 1} and all(float(s.min()) < 1.0 for s in many.warm_scores.values())


def test_out_of_fold_scores_standardize_with_the_training_folds_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import steadystate.hub as hub
    seen: list[np.ndarray] = []
    real = hub.fit_global_head
    monkeypatch.setattr(hub, "fit_global_head", lambda hs, y, c, *a, **k: (seen.append(np.asarray(hs)), real(hs, y, c, *a, **k))[1])
    h, y, ids = cohort(seed=5, n_subjects=10, n_per=200, rare=0.2)
    SteadyStateHead.fit_reference(h, y, ids, option_keys=KEYS, encoder_id="e", encoder_sha256="0" * 64, task="t", critical_classes=(1,))
    assert len(seen) == 6  # the full head, then five folds
    for hs in seen[1:]:
        # each fold's head sees data standardized by its own rows: mean 0 and unit spread (full-cohort statistics would leave the training subset off-centre)
        assert np.abs(hs.mean(0)).max() < 1e-8
    assert np.abs(seen[0].mean(0)).max() < 1e-8


def test_a_patch_with_a_non_positive_scale_is_refused(head: SteadyStateHead, tmp_path: Path) -> None:
    from safetensors import safe_open
    h, y, _ = cohort(seed=77, n_subjects=1, n_per=1200, rare=0.06)
    n = len(y)
    good = tmp_path / "patch.safetensors"
    head.adapt(h[: n // 2], y[: n // 2], h[n // 2 + 20 :], y[n // 2 + 20 :], out_path=good, subject_id="new")
    with safe_open(good, framework="pt") as f:
        meta, tensors = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    assert (tensors["h_inv_sd"] > 0).all()
    for name, value in (("zero", 0.0), ("negative", -1.0)):
        bad = {k: v.clone() for k, v in tensors.items()}
        bad["h_inv_sd"][0] = value
        save_file(bad, str(tmp_path / f"{name}.safetensors"), metadata=meta)
        with pytest.raises(Refused, match="h_inv_sd"):
            read_patch(tmp_path / f"{name}.safetensors")
