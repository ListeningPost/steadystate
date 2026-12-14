import numpy as np
import pytest

from steadystate.splits import GUARD_SEC, SkipSubject, rare_events, split_events, split_fraction, split_prefix, split_session


def _forward(sp, ts):
    """fit < select < certify < test, each pair separated by at least the guard gap, and no index reused."""
    parts = [sp.fit, sp.select, sp.certify, sp.test]
    for a, b in zip(parts, parts[1:]):
        assert ts[a].max() + GUARD_SEC <= ts[b].min() + 1e-9, "a later slice starts inside the guard gap of the earlier one"
    allidx = np.concatenate(parts)
    assert len(allidx) == len(set(allidx.tolist())), "a window is in two slices"


def test_events_protocol_is_forward_and_each_slice_holds_its_own_event():
    ts = np.arange(0, 40000, 8.0)
    y = np.zeros(len(ts), dtype=int)
    for start in (4000, 12000, 20000, 30000):  # four seizures, 40 s each
        y[(ts >= start) & (ts < start + 40)] = 1
    sp = split_events(ts, y, crit=1)
    _forward(sp, ts)
    assert y[sp.fit].sum() > 0 and y[sp.select].sum() > 0 and y[sp.certify].sum() > 0 and y[sp.test].sum() > 0


def test_events_protocol_skips_a_patient_with_too_few_seizures_and_says_why():
    ts = np.arange(0, 40000, 8.0)
    y = np.zeros(len(ts), dtype=int)
    y[(ts >= 4000) & (ts < 4040)] = 1
    y[(ts >= 12000) & (ts < 12040)] = 1
    with pytest.raises(SkipSubject, match="rare events"):
        split_events(ts, y, crit=1)


def test_nearby_rare_windows_are_one_event():
    t = np.array([100.0, 108.0, 116.0, 5000.0, 5008.0])
    y = np.ones(5, dtype=int)
    assert len(rare_events(t, y, 1)) == 2


def test_session_protocol_fits_on_night_one_only_and_tests_on_night_two_only():
    ts = np.concatenate([np.arange(2000) * 30.0, 100_000 + np.arange(2000) * 30.0])
    sess = np.concatenate([np.zeros(2000, int), np.ones(2000, int)])
    for minutes in (5, 30, None):
        sp = split_session(ts, sess, minutes)
        _forward(sp, ts)
        assert set(sess[sp.fit]) == {0} and set(sess[sp.select]) == {0} and set(sess[sp.certify]) == {0} and set(sess[sp.test]) == {1}
    small = split_session(ts, sess, 5)
    assert len(small.fit) <= 11  # five minutes of 30 s epochs


def test_prefix_protocol_never_tests_on_what_it_fitted():
    ts = np.concatenate([np.arange(300) * 8.0, 100_000 + np.arange(300) * 8.0])
    sess = np.concatenate([np.zeros(300, int), np.ones(300, int)])
    sp = split_prefix(ts, sess)
    assert set(sess[sp.test]) == {1}
    assert len(set(sp.fit.tolist()) & set(sp.test.tolist())) == 0
    assert ts[sp.test].min() > ts[sp.certify].max() and ts[sp.certify].min() > ts[sp.select].max()
    # the 60 s guard applies to the slices of session 1 (fit includes session 0 and the session-1 prefix)
    s1_fit = sp.fit[sess[sp.fit] == 1]
    for a_, b_ in ((s1_fit, sp.select), (sp.select, sp.certify), (sp.certify, sp.test)):
        assert ts[a_].max() + GUARD_SEC <= ts[b_].min() + 1e-9


def test_fraction_protocol_is_forward():
    ts = np.arange(900) * 8.0
    _forward(split_fraction(ts), ts)


def test_chb_timeline_never_overlaps_and_handles_rollover_and_multiday_gaps():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ext", "scripts/01_extract_embeddings.py")
    ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
    mk = lambda f, clock: {"file": f, "clock": clock, "seizures": []}
    # a normal midnight rollover, then a 26 h gap whose clock is LATER than the previous file's (the case a "clock < previous" test misses), then a 24:xx clock
    entries = [mk("a", 23 * 3600), mk("b", 3600), mk("c", 3 * 3600), mk("d", 24 * 3600 + 600)]
    dur = {k: 3600.0 for k in "abcd"}
    t0 = ext.chb_timeline(entries, dur)
    order = [t0[k] for k in "abcd"]
    assert all(order[i] + dur["abcd"[i]] <= order[i + 1] + 1e-9 for i in range(3)), order


def _bare_embedder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ext", "scripts/01_extract_embeddings.py")
    ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
    e = ext.Embedder.__new__(ext.Embedder)  # no model is loaded: only the signal cache logic is under test
    e._raw_cache = None
    return ext, e


def _raw(value: float):
    import mne
    data = np.random.default_rng(int(value)).normal(size=(2, 256 * 20)) * value * 1e-6  # distinct, non-constant signals (a constant is removed by the high-pass filter)
    info = mne.create_info(["FP1-F7", "FP2-F8"], 256.0, "eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_labram_signal_cache_is_keyed_on_an_explicit_key_never_on_object_identity():
    pytest.importorskip("mne")
    ext, e = _bare_embedder()
    with pytest.raises(ValueError, match="explicit cache_key"):
        e._labram_signal(_raw(1.0), None, None)  # a Raw with no key is refused (the old code keyed it on id(raw))
    a, _ = e._labram_signal(_raw(1.0), "rec-a", None)
    # a different recording that may well reuse the first one's memory address: with its own key it must not get the first one's signal
    for _ in range(50):
        b, _ = e._labram_signal(_raw(7.0), "rec-b", None)
        assert not np.allclose(a, b)
        a, _ = e._labram_signal(_raw(1.0), "rec-a", None)
    again, _ = e._labram_signal(_raw(99.0), "rec-a", None)  # the same key IS served from the cache (that is the point of the cache)
    assert np.allclose(again, a)


def test_labram_channels_are_deterministic_and_fixed_by_the_electrode_set():
    pytest.importorskip("mne")
    ext, e = _bare_embedder()
    import mne
    info = mne.create_info(["FP1-F7", "FP1-F3", "F3-C3", "FP2-F8"], 256.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(4, 256 * 20)) * 1e-6, info, verbose="ERROR")
    _, names = e._labram_signal(raw, "x", None)
    assert names == sorted(names)
    _, fixed = e._labram_signal(raw, "y", ["FP1", "FP2"])
    assert fixed == ["FP1", "FP2"]
    with pytest.raises(ValueError, match="not in the recording"):
        e._labram_signal(raw, "z", ["FP1", "O1"])
