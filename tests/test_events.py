import numpy as np

from steadystate.events import event_metrics, seizure_handling

W = 8.0


def stream(n=1000):
    return np.arange(n) * W


def test_a_detected_event_and_a_merged_false_alarm_burst():
    ts = stream(); y = np.zeros(1000, int); y[100:105] = 1; y[600:606] = 1   # two seizures
    p = np.zeros(1000, int); p[102] = 1                                          # catches the first only
    p[300:308] = 1                                                               # 8 adjacent false windows = ONE alarm
    p[800] = 1; p[803] = 1                                                       # two close false windows (24 s apart) = one alarm
    m = event_metrics(ts, y, p, window_sec=W)
    assert (m.n_events, m.detected) == (2, 1) and m.sensitivity == 0.5
    assert m.n_alarms == 3 and m.false_alarms == 2
    assert abs(m.hours - 1000 * W / 3600) < 1e-9 and abs(m.fa_per_hour - 2 / m.hours) < 1e-9


def test_false_windows_inside_the_refractory_of_a_true_one_join_its_alarm_and_are_not_counted_false():
    ts = stream(); y = np.zeros(1000, int); y[100:103] = 1
    p = np.zeros(1000, int); p[102] = 1; p[105] = 1                              # the second window is 24 s after the true one: one alarm, true
    m = event_metrics(ts, y, p, window_sec=W)
    assert m.n_alarms == 1 and m.false_alarms == 0 and m.detected == 1


def test_no_events_gives_nan_sensitivity_and_still_counts_false_alarms():
    ts = stream(); y = np.zeros(1000, int); p = np.zeros(1000, int); p[10] = 1
    m = event_metrics(ts, y, p, window_sec=W)
    assert np.isnan(m.sensitivity) and m.false_alarms == 1


def test_seizure_handling_separates_catches_flags_and_silent_misses():
    ts = stream(20); y = np.zeros(20, int); y[2:6] = 1
    covered = np.ones(20, bool); abstained = np.zeros(20, bool)
    covered[3] = False                    # window 3: confident non-seizure singleton -> silent miss
    abstained[4] = True                   # window 4: abstained (flagged)
    h = seizure_handling(y, covered, abstained, ts)
    assert h["seizure_windows"] == 4
    assert abs(h["windows_handled"] - 0.75) < 1e-9 and abs(h["silent_miss_windows"] - 0.25) < 1e-9
    assert abs(h["windows_flagged_abstain"] - 0.25) < 1e-9 and h["events"] == 1 and h["events_handled"] == 1.0


def test_repaged_alarms_cannot_be_gamed_by_predicting_positive_everywhere():
    ts = np.arange(0, 3600, 8.0)
    y = np.zeros(len(ts), int); y[200:210] = 1                      # one seizure
    always = np.ones(len(ts), int)
    merged = event_metrics(ts, y, always, window_sec=8.0)
    repaged = event_metrics(ts, y, always, window_sec=8.0, alarm_mode="repaged")
    assert merged.false_alarms == 0 and merged.fa_per_hour == 0.0   # the flaw: one giant alarm that overlaps the seizure
    assert repaged.detected == 1 and repaged.fa_per_hour > 50.0     # paged about once a minute


def test_repaged_equals_merged_on_isolated_alarms():
    ts = np.arange(0, 7200, 8.0)
    y = np.zeros(len(ts), int); y[100:104] = 1
    pred = np.zeros(len(ts), int); pred[101] = 1; pred[400:402] = 1; pred[700] = 1
    a = event_metrics(ts, y, pred, window_sec=8.0); b = event_metrics(ts, y, pred, window_sec=8.0, alarm_mode="repaged")
    assert (a.n_alarms, a.false_alarms, a.detected) == (b.n_alarms, b.false_alarms, b.detected) == (3, 2, 1)
