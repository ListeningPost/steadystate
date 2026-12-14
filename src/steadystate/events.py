"""Event-level seizure metrics, the ones a clinician reads: how many real seizures were detected, and how many false alarms per hour.

Window-level recall counts 8 s windows; a seizure is one event of many windows. Definitions (all stated here because every one of them changes the number):
  * a ground-truth EVENT is a run of positive windows; positive windows closer than `merge_gap_sec` belong to one event;
  * an event is DETECTED when at least one predicted-positive window is itself a ground-truth positive window (it overlaps the annotated seizure);
  * the predicted-positive windows are merged into ALARMS: windows closer than `refractory_sec` are one alarm (the clinician is paged once);
  * an alarm is FALSE when none of its windows is a ground-truth positive window; false alarms per hour use the recorded hours of the test stream (windows x window length), not wall-clock between files.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EventMetrics:
    n_events: int
    detected: int
    sensitivity: float  # detected / n_events, nan when the stream holds no event
    n_alarms: int
    false_alarms: int
    hours: float
    fa_per_hour: float


def _runs(t: np.ndarray, gap: float) -> list[tuple[int, int]]:
    """Index ranges [a, b] (inclusive, into the sorted array `t`) of runs whose consecutive gaps are <= gap."""
    if len(t) == 0:
        return []
    out, a = [], 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > gap:
            out.append((a, i - 1)); a = i
    out.append((a, len(t) - 1))
    return out


def event_metrics(ts: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, *, window_sec: float, refractory_sec: float = 60.0, merge_gap_sec: float = 60.0, alarm_mode: str = "merged") -> EventMetrics:
    """alarm_mode 'merged' (the original definition): predicted-positive windows closer than refractory_sec form ONE alarm however long the run is, so a stream that is positive almost everywhere is a single alarm that overlaps a seizure
    and scores as perfect. 'repaged': the clinician is paged at the first positive window and again at the first positive window at least refractory_sec after the previous page; an alarm owns the positive windows up to the next page and
    is false when none of them is a true seizure window. The two agree on isolated alarms; they differ on sustained runs, and 'repaged' is the one that cannot be gamed by predicting positive everywhere."""
    if alarm_mode not in ("merged", "repaged"):
        raise ValueError(alarm_mode)
    order = np.argsort(ts, kind="stable")
    t, yt, yp = np.asarray(ts, float)[order], np.asarray(y_true, int)[order] == 1, np.asarray(y_pred, int)[order] == 1
    hours = len(t) * window_sec / 3600.0
    pos_idx = np.where(yt)[0]
    events = [(pos_idx[a], pos_idx[b]) for a, b in _runs(t[pos_idx], merge_gap_sec)] if len(pos_idx) else []
    detected = sum(1 for lo, hi in events if np.any(yp[lo : hi + 1] & yt[lo : hi + 1]))
    pred_idx = np.where(yp)[0]
    if alarm_mode == "merged":
        alarms = [(pred_idx[a], pred_idx[b]) for a, b in _runs(t[pred_idx], refractory_sec)] if len(pred_idx) else []
        false_alarms = sum(1 for lo, hi in alarms if not np.any(yt[pred_idx[(pred_idx >= lo) & (pred_idx <= hi)]]))
    else:
        alarms, false_alarms, i = [], 0, 0
        while i < len(pred_idx):
            start = t[pred_idx[i]]; j = i
            while j < len(pred_idx) and t[pred_idx[j]] < start + refractory_sec:
                j += 1
            alarms.append((pred_idx[i], pred_idx[j - 1]))
            false_alarms += int(not np.any(yt[pred_idx[i:j]]))
            i = j
    return EventMetrics(len(events), detected, detected / len(events) if events else float("nan"), len(alarms), false_alarms, hours, false_alarms / hours if hours > 0 else float("nan"))


def seizure_handling(y_true: np.ndarray, covered: np.ndarray, abstained: np.ndarray, ts: np.ndarray, merge_gap_sec: float = 60.0, crit: int = 1) -> dict[str, float]:
    """What the conformal layer does to the real seizures. A seizure window is HANDLED when the prediction set contains the seizure class (a confident catch, or an ambiguous set that includes it) or the layer abstained
    (the window is flagged for a human); it is a SILENT MISS only when the set is the confident non-seizure singleton. Event-level: an event is handled when any of its windows is. Overall miscoverage can hide silent misses on
    99.6% non-seizure data, which is why this is reported on its own."""
    order = np.argsort(ts, kind="stable")
    t, yt, cov, ab = np.asarray(ts, float)[order], np.asarray(y_true, int)[order] == crit, np.asarray(covered, bool)[order], np.asarray(abstained, bool)[order]
    pos = np.where(yt)[0]
    if len(pos) == 0:
        return {"seizure_windows": 0, "windows_handled": float("nan"), "windows_caught_singleton": float("nan"), "windows_flagged_abstain": float("nan"), "silent_miss_windows": float("nan"), "events": 0, "events_handled": float("nan")}
    handled = cov[pos] | ab[pos]
    caught = cov[pos] & ~ab[pos]
    events = [(pos[a], pos[b]) for a, b in _runs(t[pos], merge_gap_sec)]
    ev_handled = sum(1 for lo, hi in events if np.any((cov | ab)[lo : hi + 1] & yt[lo : hi + 1]))
    return {"seizure_windows": int(len(pos)), "windows_handled": float(handled.mean()), "windows_caught_singleton": float(caught.mean()), "windows_flagged_abstain": float((ab[pos]).mean()), "silent_miss_windows": float(1.0 - handled.mean()), "events": len(events), "events_handled": ev_handled / len(events)}
