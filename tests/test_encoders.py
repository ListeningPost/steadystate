"""Tests for steadystate.encoders on SYNTHETIC waveforms only: no checkpoint, no download, no dataset. Heavy packages are faked at the single seam each encoder is built (`_load_encoder`, `_load_moment`)."""
from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

from steadystate import encoders as enc

SRC = Path(enc.__file__)


# ---------------------------------------------------------------- names and montage
def test_canonical_electrode_and_aliases():
    assert enc.canonical_electrode("EEG Fp1-Ref") == "FP1"
    assert enc.canonical_electrode("T3") == "T7" and enc.canonical_electrode("T4") == "T8"
    assert enc.canonical_electrode("EEG T5-LE") == "P7" and enc.canonical_electrode("t6") == "P8"
    assert enc.canonical_electrode("Cz") == "CZ"


def test_parse_bipolar_names():
    assert enc.parse_bipolar("FP1-F7") == "FP1-F7"
    assert enc.parse_bipolar("T8-P8-0") == "T8-P8" and enc.parse_bipolar("T8-P8-1") == "T8-P8"  # CHB-MIT stores the pair twice
    assert enc.parse_bipolar("T3-T5") == "T7-P7"  # old names
    assert enc.parse_bipolar("ECG") is None and enc.parse_bipolar("-") is None and enc.parse_bipolar("VNS") is None


def _ref_names():
    return [f"EEG {e.title()}-Ref" for e in enc.ELECTRODES_19]


def test_montage_forms_the_18_pairs_by_subtraction_and_matches_a_hand_computation():
    rng = np.random.default_rng(0); names = _ref_names(); X = rng.normal(size=(len(names), 50))
    src, pairs, out = enc.select_montage(names, "bipolar18")
    assert out == list(enc.SIENA_PAIRS) and len(pairs) == 18 and all(p is not None for p in pairs)
    Y = enc.apply_montage(X, pairs, src); idx = {enc.canonical_electrode(n): k for k, n in enumerate(names)}
    for k, pr in enumerate(enc.SIENA_PAIRS):
        a, b = pr.split("-"); np.testing.assert_allclose(Y[k], X[idx[a]] - X[idx[b]])


def test_montage_uses_recorded_bipolar_channels_and_old_names():
    names = ["T8-P8-0", "T8-P8-1", "ECG", "-"] + [p.replace("T7", "T3").replace("P7", "T5").replace("T8", "T4").replace("P8", "T6") if p not in ("T8-P8",) else "T8-P8-0" for p in enc.SIENA_PAIRS if p != "T8-P8"]
    src, pairs, out = enc.select_montage(names, "bipolar18")
    assert out == list(enc.SIENA_PAIRS) and all(p is None for p in pairs)
    assert names[src[out.index("T8-P8")]] == "T8-P8-0"  # of two channels for one pair the smallest name wins


def test_montage_names_what_is_missing():
    names = [n for n in _ref_names() if "Cz" not in n]
    with pytest.raises(ValueError, match="CZ"):
        enc.select_montage(names, "bipolar18")
    with pytest.raises(ValueError, match="unknown montage"):
        enc.select_montage(names, "nope")
    src, pairs, out = enc.select_montage(_ref_names(), "electrodes19")
    assert out == list(enc.ELECTRODES_19) and len(src) == 19


# ---------------------------------------------------------------- segmenting
def test_short_file_is_one_segment_without_margin():
    s = enc.plan_segments(int(3000 * 200), 200.0, 8.0)
    assert len(s) == 1 and s[0]["n_windows"] == 375 and s[0]["read_start_sec"] == 0.0


def test_long_file_segments_hold_whole_windows_cover_everything_and_carry_a_margin():
    fs, dur = 100.0, 3 * 3600 + 17.0
    s = enc.plan_segments(int(dur * fs), fs, 8.0, segment_sec=3600.0, margin_sec=30.0)
    assert sum(x["n_windows"] for x in s) == int(dur // 8) and len(s) == 4
    assert [x["first_window"] for x in s] == [0] + list(np.cumsum([x["n_windows"] for x in s])[:-1])
    for x in s:
        assert abs(x["stop_sec"] - x["start_sec"] - 8.0 * x["n_windows"]) < 1e-9
        assert x["read_start_sec"] == max(0.0, x["start_sec"] - 30.0) and x["read_stop_sec"] <= dur
    assert s[1]["read_start_sec"] == s[1]["start_sec"] - 30.0 and s[0]["read_start_sec"] == 0.0
    assert enc.plan_segments(10, 100.0, 8.0) == []


# ---------------------------------------------------------------- sensor dropout and resampling
def test_dropout_slots_are_absent_not_nan():
    rng = np.random.default_rng(1); x = rng.normal(size=(3, 2, 200))
    x[0, 0, :120] = np.nan       # 60% missing -> absent
    x[1, 1, :] = np.nan          # all missing -> absent
    x[2, 0, 10:30] = np.nan      # 10% missing -> interpolated, present
    filled, mask, present = enc.mask_dropout_slots(x)
    assert present.tolist() == [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    assert np.isfinite(filled).all() and (filled[0, 0] == 0).all() and (filled[1, 1] == 0).all()
    assert mask[2, 0, 10:30].sum() == 0 and mask[2, 0].sum() == 180
    np.testing.assert_allclose(filled[2, 0, 9], x[2, 0, 9]); assert abs(filled[2, 0, 20] - np.interp(20, [9, 30], [x[2, 0, 9], x[2, 0, 30]])) < 1e-12


def test_resample_steps_length_and_antialiasing():
    fs, sec = 250.0, 10.0; t = np.arange(int(fs * sec)) / fs
    slow, fast = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 100 * t)  # 100 Hz is far above the 25.6 Hz Nyquist of 51.2 Hz sampling
    ys, yf = enc.resample_steps(slow, fs, sec), enc.resample_steps(fast, fs, sec)
    assert ys.shape == (512,) and yf.shape == (512,) and enc.resample_steps(np.stack([slow, fast]), fs, sec).shape == (2, 512)
    assert np.abs(ys).max() > 0.95 and np.abs(yf[50:-50]).max() < 0.05  # the slow wave survives, the fast one is filtered, not aliased


# ---------------------------------------------------------------- representation health
def test_representation_health_flags_collapse_and_full_rank():
    rng = np.random.default_rng(2)
    good = enc.representation_health(rng.normal(size=(600, 40)))
    assert not good["collapsed"] and good["effective_rank_raw"] > 30 and good["effective_rank_z"] > 30 and good["relative_spread"] > 1.0 and good["dim"] == 40
    const = enc.representation_health(np.ones((500, 20)) * 7.0 + 1e-7 * rng.normal(size=(500, 20)))
    assert const["collapsed"] and const["relative_spread"] < 1e-2
    rank1 = enc.representation_health(np.outer(rng.normal(size=300), rng.normal(size=30)) + 5.0)
    assert rank1["collapsed"] and rank1["effective_rank_raw"] < 1.01
    assert enc.representation_health(np.full((10, 4), np.nan))["collapsed"]
    h = rng.normal(size=(100, 8)) + 3.0; assert abs(enc.representation_health(h)["relative_spread"] - h.std(0).mean() / (np.abs(h.mean(0)).mean() + 1e-9)) < 1e-12


# ---------------------------------------------------------------- lazy imports
def test_module_level_imports_are_numpy_scipy_stdlib_only():
    tree = ast.parse(SRC.read_text()); top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0])
    assert top <= {"__future__", "warnings", "fractions", "typing", "numpy"}, top


def test_import_and_pure_helpers_work_with_the_optional_packages_blocked():
    code = textwrap.dedent("""
        import importlib.abc, sys
        sys.path.insert(0, SRCDIR)
        BLOCK = {"mne", "momentfm", "braindecode", "wfdb", "universal_brain"}
        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BLOCK:
                    raise ImportError("blocked: " + name)
        sys.meta_path.insert(0, Blocker())
        import numpy as np
        import steadystate.encoders as e
        assert not (BLOCK & set(m.split(".")[0] for m in sys.modules)), "an optional package was imported at import time"
        assert e.canonical_electrode("T3") == "T7" and e.plan_segments(1600, 200.0, 8.0)
        assert e.representation_health(np.random.default_rng(0).normal(size=(50, 6)))["dim"] == 6
        for call in (lambda: e.embed_eeg("x.edf"), lambda: e.embed_timeseries(np.zeros((1, 1, 2500)), 250.0)):
            try:
                call()
            except ImportError as err:
                assert "pip install listeningpost-steadystate[" in str(err), err
            else:
                raise SystemExit("no ImportError")
        print("OK")
    """)
    code = code.replace("SRCDIR", repr(str(SRC.parents[1])))
    r = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout + r.stderr


# ---------------------------------------------------------------- embed_eeg with a synthetic recording and a fake encoder
class FakeEncoder:
    """features from the window itself (std per channel, tiled to 16 dims): deterministic, no weights"""
    id, revision = "fake/encoder", "synthetic"

    def __call__(self, x):
        s = x.std(axis=2); h = np.tile(s, (1, 16 // s.shape[1] + 1))[:, :16].astype(np.float32)
        return h, np.stack([h, 0.5 * h, 0.25 * h], axis=1)


def _raw(dur_sec, sf=100.0, names=None, seed=0):
    mne = pytest.importorskip("mne"); rng = np.random.default_rng(seed); names = names or _ref_names()
    t = np.arange(int(dur_sec * sf)) / sf
    data = np.stack([1e-5 * np.sin(2 * np.pi * (3 + k) * t + k) + 2e-6 * rng.normal(size=len(t)) for k in range(len(names))])
    return mne.io.RawArray(data, mne.create_info(names, sf, "eeg"), verbose="ERROR")


def test_embed_eeg_on_a_synthetic_recording(monkeypatch):
    monkeypatch.setattr(enc, "_load_encoder", lambda *a, **k: FakeEncoder())
    out = enc.embed_eeg(_raw(200.0), encoder="cbramod", window_sec=8.0, device="cpu")
    assert out["h"].shape == (25, 16) and out["h_layers"].shape == (25, 3, 16) and out["channels"] == list(enc.SIENA_PAIRS) and out["window_sec"] == 8.0
    np.testing.assert_allclose(out["t_start"], 8.0 * np.arange(25)); assert not out["health"]["collapsed"] and out["n_flat"] == 0
    with pytest.raises(ValueError, match="whole number"):
        enc.embed_eeg(_raw(60.0), window_sec=2.5, device="cpu")


def test_embed_eeg_segmenting_matches_the_unsegmented_embedding(monkeypatch):
    monkeypatch.setattr(enc, "_load_encoder", lambda *a, **k: FakeEncoder())
    raw = _raw(400.0)
    whole = enc.embed_eeg(raw, window_sec=8.0, device="cpu")
    monkeypatch.setattr(enc, "LONG_FILE_SEC", 100.0)
    seg = enc.embed_eeg(raw, window_sec=8.0, device="cpu", segment_sec=80.0, margin_sec=30.0)
    assert seg["h"].shape == whole["h"].shape and np.array_equal(seg["t_start"], whole["t_start"])
    interior = slice(5, -5)  # the file's own first and last seconds have no margin on one side in either run; everything else must agree
    np.testing.assert_allclose(seg["h"][interior], whole["h"][interior], rtol=2e-3, atol=1e-4)


def test_embed_eeg_warns_on_a_collapsed_embedding(monkeypatch):
    class Flat(FakeEncoder):
        def __call__(self, x):
            return np.ones((len(x), 16), np.float32), None

    monkeypatch.setattr(enc, "_load_encoder", lambda *a, **k: Flat())
    with pytest.warns(RuntimeWarning, match="collapsed"):
        out = enc.embed_eeg(_raw(120.0), window_sec=8.0, device="cpu")
    assert out["health"]["collapsed"] and out["h_layers"] is None


# ---------------------------------------------------------------- embed_timeseries with a fake MOMENT
class FakeMoment:
    """768-d 'embedding' = the slot's step mean broadcast with a ramp: deterministic, honours the input mask"""

    def __call__(self, x_enc, input_mask):
        import torch

        w = (x_enc[:, 0] * input_mask).sum(-1) / input_mask.sum(-1).clamp(min=1)
        class Out:
            embeddings = w[:, None] + torch.linspace(0, 1, 768)[None]
        return Out()


def _fake_load(device, revision):
    torch = pytest.importorskip("torch")
    return FakeMoment(), torch


@pytest.mark.filterwarnings("ignore:the MOMENT embedding matrix is collapsed:RuntimeWarning")  # the fake encoder is rank one on purpose
def test_embed_timeseries_dropout_slots_and_channel_identity(monkeypatch):
    monkeypatch.setattr(enc, "_load_moment", _fake_load)
    rng = np.random.default_rng(3); fs, sec = 250.0, 10.0; n, c, t = 4, 3, int(fs * sec)
    x = rng.normal(size=(n, c, t)) + np.array([0.0, 5.0, -5.0])[None, :, None]
    x[1, 2, : int(0.6 * t)] = np.nan  # 60% dropout -> absent, no NaN anywhere
    x[2, 0, :] = np.nan               # whole slot gone
    x[3, 1, 100:200] = np.nan         # 100 samples: interpolated and masked, still present
    out = enc.embed_timeseries(x, fs, window_sec=sec, device="cpu")
    assert out["h"].shape == (n, c * 768 + c) and np.isfinite(out["h"]).all() and out["slots"].shape == (n, c, 768)
    assert out["present"].tolist() == [[1, 1, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]]
    assert (out["slots"][1, 2] == 0).all() and (out["slots"][2, 0] == 0).all() and (out["slots"][0, 0] != 0).any()
    np.testing.assert_array_equal(out["h"][:, -c:], out["present"]); np.testing.assert_allclose(out["t_start"], sec * np.arange(n))
    swapped = enc.embed_timeseries(x[:, ::-1], fs, window_sec=sec, device="cpu")  # channel identity: reversing the channels reverses the slots, nothing is mixed
    np.testing.assert_allclose(swapped["slots"][0], out["slots"][0, ::-1], atol=1e-5)
    one = enc.embed_timeseries(x[0], fs, window_sec=sec, device="cpu"); assert one["h"].shape == (1, c * 768 + c)
    with pytest.raises(ValueError, match="fs \\* window_sec"):
        enc.embed_timeseries(x, fs, window_sec=5.0, device="cpu")


def test_embed_timeseries_warns_when_everything_is_absent(monkeypatch):
    monkeypatch.setattr(enc, "_load_moment", _fake_load)
    x = np.full((3, 2, 2500), np.nan)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); out = enc.embed_timeseries(x, 250.0, window_sec=10.0, device="cpu")
    assert (out["present"] == 0).all() and np.isfinite(out["h"]).all() and any("collapsed" in str(x_.message) for x_ in w)


# ---------------------------------------------------------------- Temple (TUSZ / TUAR / TUEG) channel names, synthetic only
_TUH_OLD = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}  # TUH writes the old 10-20 names
_TUH_EXTRA = ["EEG A1-REF", "EEG A2-REF", "EEG 26-REF", "EEG 27-REF", "EEG SP1-REF", "EEG T1-REF", "EEG LOC-REF", "EKG1", "EMG", "PHOTIC-REF", "IBI", "BURSTS", "SUPPR", "RESP1"]


def _tuh_names(tag: str, extras: bool = True, drop: tuple[str, ...] = ()):
    names = [f"EEG {_TUH_OLD.get(e, e)}-{tag}" for e in enc.ELECTRODES_19 if e not in drop]
    return names + (_TUH_EXTRA if extras else [])


@pytest.mark.parametrize("tag", ["REF", "LE", "AR"])
def test_temple_names_normalise_and_extras_are_dropped(tag):
    names = _tuh_names(tag)
    assert enc.canonical_electrode(f"EEG FP1-{tag}") == "FP1" and enc.canonical_electrode(f"EEG T3-{tag}") == "T7" and enc.canonical_electrode(f"EEG T6-{tag}") == "P8"
    rep = enc.normalize_temple_channels(names)
    assert list(rep["electrodes"]) == list(enc.ELECTRODES_19) and rep["missing"] == [] and rep["reference"] == tag
    assert set(rep["dropped"]) == set(_TUH_EXTRA) and enc.parse_bipolar(f"EEG FP1-{tag}") is None  # a reference tag is not a second electrode
    assert enc.normalize_temple_channels(["EEG FP1-REF", "EEG FP2-LE"])["reference"] == "mixed"
    assert enc.normalize_temple_channels(["EEG FP1"])["reference"] is None


@pytest.mark.parametrize("tag", ["REF", "LE", "AR"])
def test_temple_montage_is_the_siena_subtraction_in_any_channel_order(tag):
    rng = np.random.default_rng(3); names = _tuh_names(tag); order = rng.permutation(len(names)); names = [names[i] for i in order]
    X = rng.normal(size=(len(names), 60)); src, pairs, out = enc.select_montage(names, "bipolar18")
    assert out == list(enc.SIENA_PAIRS) and all(p is not None for p in pairs)
    Y = enc.apply_montage(X, pairs, src); idx = {enc.canonical_electrode(n): k for k, n in enumerate(names) if enc.canonical_electrode(n) in enc.ELECTRODES_19}
    for k, pr in enumerate(enc.SIENA_PAIRS):
        a, b = pr.split("-"); np.testing.assert_allclose(Y[k], X[idx[a]] - X[idx[b]])  # T3/T4/T5/T6 land on T7/T8/P7/P8
    assert all("EKG" not in names[i] and "PHOTIC" not in names[i] for pr in pairs for i in pr)  # extras are never used
    s19, p19, o19 = enc.select_montage(names, "electrodes19"); assert o19 == list(enc.ELECTRODES_19) and all(p is None for p in p19)


def test_temple_too_few_channels_fails_loudly():
    for drop in (("CZ",), ("T3", "T4", "T5", "T6"), tuple(enc.ELECTRODES_19[:8])):
        names = _tuh_names("REF", drop=tuple(enc.CHANNEL_ALIAS.get(d, d) for d in drop))
        rep = enc.normalize_temple_channels(names); assert rep["missing"]
        with pytest.raises(enc.ChannelSelectionError, match="only .* of the") as e:
            enc.select_montage(names, "bipolar18")
        assert isinstance(e.value, ValueError) and rep["missing"][0] in str(e.value)
    with pytest.raises(enc.ChannelSelectionError, match="only"):
        enc.select_montage(["EEG FP1-REF", "EKG1", "PHOTIC-REF"], "electrodes19")
    with pytest.raises(enc.ChannelSelectionError):
        enc.select_montage(["EKG1", "EMG", "RESP1"], "bipolar18")


@pytest.mark.parametrize("tag", ["REF", "LE", "AR"])
def test_embed_eeg_on_a_temple_style_recording_equals_the_canonical_one(monkeypatch, tag):
    monkeypatch.setattr(enc, "_load_encoder", lambda *a, **k: FakeEncoder())
    canon = _raw(120.0, sf=250.0)  # TUH rates are 250 / 256 / 400 / 512 Hz
    tuh_names = _tuh_names(tag, extras=False); extras = _raw(120.0, sf=250.0, names=_TUH_EXTRA, seed=9)
    tuh = _raw(120.0, sf=250.0, names=tuh_names); tuh.add_channels([extras], force_update_info=True)
    assert len(tuh.ch_names) == 19 + len(_TUH_EXTRA)
    a = enc.embed_eeg(canon, window_sec=8.0, device="cpu"); b = enc.embed_eeg(tuh, window_sec=8.0, device="cpu")
    assert b["channels"] == list(enc.SIENA_PAIRS) and b["h"].shape == (15, 16)
    np.testing.assert_allclose(b["h"], a["h"], rtol=1e-5, atol=1e-6); np.testing.assert_allclose(b["t_start"], a["t_start"])
    short = tuh.copy().drop_channels([n for n in tuh.ch_names if "CZ" in n])
    with pytest.raises(enc.ChannelSelectionError, match="CZ"):
        enc.embed_eeg(short, window_sec=8.0, device="cpu")
