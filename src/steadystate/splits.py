"""Forward-in-time splits per dataset protocol: fit / select / certify / test, each separated by a guard gap, never shuffled.

`select` is where the solver picks its hyperparameters (beta, ridge, anchor weight); `certify` is a DIFFERENT slice that only the gate and the conformal calibration read. Using one slice for both (as a single "check" split does) lets the
selection inflate the gate's pass rate. A subject that cannot be split under its protocol raises SkipSubject with the reason, and the benchmark reports it instead of quietly dropping it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GUARD_SEC = 60.0


class SkipSubject(Exception):
    """The subject has too little data (or too few rare events) for the protocol: reported, never silently dropped."""


@dataclass
class Split:
    fit: np.ndarray
    select: np.ndarray
    certify: np.ndarray
    test: np.ndarray
    note: str = ""


def _window(order: np.ndarray, ts: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Indices (in time order) with lo < ts <= hi."""
    m = (ts > lo) & (ts <= hi)
    return order[m]


def _need(name: str, idx: np.ndarray, n: int) -> None:
    if len(idx) < n:
        raise SkipSubject(f"{name} slice has {len(idx)} windows (need {n})")


def rare_events(ts: np.ndarray, y: np.ndarray, cls: int, gap_sec: float = 300.0) -> list[tuple[float, float]]:
    """Runs of the critical class in time order; windows closer than gap_sec belong to one event (one seizure, split over a few 8 s windows)."""
    t = np.sort(ts[y == cls])
    if len(t) == 0:
        return []
    events, start, prev = [], t[0], t[0]
    for x in t[1:]:
        if x - prev > gap_sec:
            events.append((start, prev)); start = x
        prev = x
    events.append((start, prev))
    return events


def split_events(ts: np.ndarray, y: np.ndarray, crit: int, guard: float = GUARD_SEC, min_events: int = 4) -> Split:
    """CHB-MIT protocol: fit = everything up to the end of rare event 1 (the patient's baseline plus their first seizure); select = through event 2; certify = through event 3; test = everything after event 3.
    The gate and the test then both see later rare events the patch never saw. Needs at least `min_events` rare events (3 to calibrate, 1 or more to test)."""
    order = np.argsort(ts, kind="stable")
    t = ts[order]
    ev = rare_events(t, y[order], crit)
    if len(ev) < min_events:
        raise SkipSubject(f"{len(ev)} rare events (need {min_events}: three to calibrate, at least one to test)")
    e1, e2, e3 = ev[0][1], ev[1][1], ev[2][1]
    fit = _window(order, t, -np.inf, e1)
    sel = _window(order, t, e1 + guard, e2)
    cer = _window(order, t, e2 + guard, e3)
    tst = _window(order, t, e3 + guard, np.inf)
    _need("fit", fit, 50); _need("select", sel, 20); _need("certify", cer, 20); _need("test", tst, 50)
    return Split(fit, sel, cer, tst, note=f"events={len(ev)}")


def split_session(ts: np.ndarray, session: np.ndarray, calib_minutes: float | None, guard: float = GUARD_SEC) -> Split:
    """Sleep-EDF protocol: calibrate on session 0 (night 1), test on session 1 (night 2). The last 30% of night 1 is reserved (select, then certify, in halves); fit is the first `calib_minutes`
    of night 1 (a calibration-budget sweep) or, for None, the first 70% of it. Night 1 windows are time-ordered, so nothing selected or certified is earlier than anything fitted."""
    order = np.argsort(ts, kind="stable")
    n1 = order[session[order] == 0]
    n2 = order[session[order] == 1]
    if len(n1) < 200 or len(n2) < 100:
        raise SkipSubject(f"night 1 has {len(n1)} windows and night 2 has {len(n2)} (need 200 and 100)")
    t1 = ts[n1]
    cut70, cut85 = t1[int(0.70 * len(n1))], t1[int(0.85 * len(n1))]
    fit_hi = cut70 if calib_minutes is None else min(t1[0] + calib_minutes * 60.0, cut70)
    fit = n1[t1 <= fit_hi]
    sel = n1[(t1 > cut70 + guard) & (t1 <= cut85)]
    cer = n1[t1 > cut85 + guard]
    _need("fit", fit, 8); _need("select", sel, 20); _need("certify", cer, 20)
    return Split(fit, sel, cer, n2, note=f"calib_minutes={calib_minutes}")


def split_prefix(ts: np.ndarray, session: np.ndarray, prefix_frac: float = 0.15, guard: float = GUARD_SEC) -> Split:
    """BCIC-IV-2a protocol: fit = all of session 0 plus the first `prefix_frac` of session 1; then select (next 10%), certify (next 10%) and test (the remaining ~65%) from session 1, in time order."""
    order = np.argsort(ts, kind="stable")
    s0 = order[session[order] == 0]
    s1 = order[session[order] == 1]
    if len(s0) < 50 or len(s1) < 100:
        raise SkipSubject(f"session 0 has {len(s0)} trials and session 1 has {len(s1)}")
    n = len(s1)
    a, b, c = int(prefix_frac * n), int((prefix_frac + 0.10) * n), int((prefix_frac + 0.20) * n)
    t1 = ts[s1]
    fit = np.concatenate([s0, s1[:a]])
    t_fit = t1[a - 1]
    # each later slice starts at least `guard` seconds after the previous one ends (trials are seconds apart, so this drops several between slices)
    sel = s1[(t1 > t_fit + guard) & (np.arange(n) < b)]
    t_sel = t1[b - 1] if len(sel) else t_fit
    cer = s1[(t1 > t_sel + guard) & (np.arange(n) < c)]
    t_cer = t1[c - 1] if len(cer) else t_sel
    tst = s1[t1 > t_cer + guard]
    _need("select", sel, 10); _need("certify", cer, 10); _need("test", tst, 40)
    return Split(fit, sel, cer, tst, note=f"prefix_frac={prefix_frac}")


def split_fraction(ts: np.ndarray, guard: float = GUARD_SEC, fit_frac: float = 0.25, sel_frac: float = 0.10, cer_frac: float = 0.10) -> Split:
    """Plain forward-in-time fractions (the synthetic smoke cohort and any dataset with no stated protocol)."""
    order = np.argsort(ts, kind="stable")
    t = ts[order]; n = len(order)
    e0, e1, e2 = t[int(fit_frac * n) - 1], t[int((fit_frac + sel_frac) * n) - 1], t[int((fit_frac + sel_frac + cer_frac) * n) - 1]
    fit = _window(order, t, -np.inf, e0)
    sel = _window(order, t, e0 + guard, e1)
    cer = _window(order, t, e1 + guard, e2)
    tst = _window(order, t, e2 + guard, np.inf)
    _need("fit", fit, 20); _need("select", sel, 10); _need("certify", cer, 10); _need("test", tst, 20)
    return Split(fit, sel, cer, tst)


def split_subject(protocol: str, ts: np.ndarray, y: np.ndarray, session: np.ndarray, crit: int | None, calib_minutes: float | None = None) -> Split:
    if protocol == "events":
        if crit is None:
            raise SkipSubject("the events protocol needs a critical class")
        return split_events(ts, y, crit)
    if protocol == "session":
        return split_session(ts, session, calib_minutes)
    if protocol == "prefix":
        return split_prefix(ts, session)
    if protocol == "fraction":
        return split_fraction(ts)
    raise ValueError(f"unknown protocol {protocol!r}")
