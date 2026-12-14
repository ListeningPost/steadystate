"""Online Adaptive Conformal Inference (ACI) for provable risk control under continuous sensor drift (LP Method M4).

Reference: Gibbs & Candès (2021), "Adaptive Conformal Inference Under Distribution Shift".
At each chronological window t:
  1. Compute quantile q_t at level (1 - alpha_t) over a sliding window of recent non-conformity scores.
  2. Emit prediction set C_t = { c : 1 - p_t(c) <= q_t } (guaranteed non-empty via argmax fallback if alpha_t >= 1).
  3. If |C_t| > 1 (or |C_t| == 0), flag `abstain = True` (escalate to clinician / human reviewer).
  4. When feedback arrives (or online evaluation reveals y_t), update:
       err_t = 1[y_t not in C_t]
       alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 0.0, 1.0)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConformalStreamResult:
    alpha_target: float
    gamma: float
    empirical_miscoverage: float
    selective_error_rate: float
    abstention_rate: float
    avg_set_size: float
    critical_class_miscoverage: float | None
    covered: np.ndarray  # bool [T]
    abstained: np.ndarray  # bool [T]
    set_sizes: np.ndarray  # int [T]
    alpha_trace: np.ndarray  # float [T]
    rolling_error: np.ndarray  # float [T]


class AdaptiveConformalRiskController:
    """Online Conformal Risk Controller with clinician-abstention signaling."""

    def __init__(
        self,
        alpha_target: float = 0.05,
        gamma: float = 0.01,
        window_size: int = 250,
        frozen: bool = False,
    ) -> None:
        if not (0.0 < alpha_target < 1.0):
            raise ValueError("alpha_target must be in (0, 1)")
        if gamma < 0.0:
            raise ValueError("gamma must be >= 0")
        self.alpha_target = float(alpha_target)
        self.frozen = bool(frozen)  # static split conformal: the calibration scores and alpha are never updated from the stream (the baseline online ACI is compared against, on the same set-miscoverage metric)
        self.gamma = 0.0 if self.frozen else float(gamma)
        self.window_size = int(window_size)
        self._scores: deque[float] = deque(maxlen=self.window_size)
        self.alpha_t = float(alpha_target)

    def calibrate(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> None:
        """Warm-start non-conformity score buffer from labeled calibration slice."""
        p = np.asarray(probs_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        self._scores.clear()
        scores = 1.0 - p[np.arange(len(y)), y]
        for s in scores[-self.window_size :]:
            self._scores.append(float(s))
        self.alpha_t = self.alpha_target

    def _current_threshold(self) -> float:
        if self.alpha_t <= 0.0:
            return 1.0
        if self.alpha_t >= 1.0:
            return -1.0
        if not self._scores:
            return 1.0 - self.alpha_t
        arr = np.fromiter(self._scores, dtype=np.float64)
        n = len(arr)
        q_level = min(1.0, max(0.0, np.ceil((n + 1) * (1.0 - self.alpha_t)) / n))
        return float(np.quantile(arr, q_level, method="higher"))

    def predict_set(self, probs_row: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (prediction_set_indices, abstain_flag) for a single window's probabilities."""
        p = np.asarray(probs_row, dtype=np.float64)
        q = self._current_threshold()
        scores = 1.0 - p
        pred_set = np.where(scores <= q)[0]
        if len(pred_set) == 0:
            # Empty set means extreme uncertainty -> abstain and fall back to top-1 for reporting
            return pred_set, True
        abstain = len(pred_set) > 1
        return pred_set, abstain

    def update(self, probs_row: np.ndarray, y_true: int, pred_set: np.ndarray) -> bool:
        """Record realized label and update online alpha_t; returns True if y_true was covered."""
        covered = bool(int(y_true) in pred_set)
        if self.frozen:
            return covered
        err_t = 0.0 if covered else 1.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha_target - err_t), 0.0, 1.0))
        self._scores.append(float(1.0 - probs_row[int(y_true)]))
        return covered

    def evaluate_stream(
        self,
        probs_stream: np.ndarray,
        y_stream: np.ndarray,
        *,
        critical_classes: tuple[int, ...] = (),
        rolling_window: int = 100,
    ) -> ConformalStreamResult:
        """Run chronological online ACI evaluation across an entire session stream."""
        p = np.asarray(probs_stream, dtype=np.float64)
        y = np.asarray(y_stream, dtype=np.int64)
        t_len = len(y)

        covered = np.zeros(t_len, dtype=bool)
        abstained = np.zeros(t_len, dtype=bool)
        set_sizes = np.zeros(t_len, dtype=np.int32)
        alpha_trace = np.zeros(t_len, dtype=np.float64)
        singleton_err = np.zeros(t_len, dtype=bool)

        for t in range(t_len):
            alpha_trace[t] = self.alpha_t
            c_set, abstain = self.predict_set(p[t])
            abstained[t] = abstain
            set_sizes[t] = len(c_set)
            cov = self.update(p[t], int(y[t]), c_set)
            covered[t] = cov
            if not abstain and len(c_set) == 1:
                singleton_err[t] = int(c_set[0]) != int(y[t])

        errs = (~covered).astype(np.float64)
        # Causal rolling empirical error trace for Hero Chart 2
        csum = np.cumsum(np.insert(errs, 0, 0.0))
        rolling = np.empty(t_len, dtype=np.float64)
        for t in range(t_len):
            start = max(0, t + 1 - rolling_window)
            rolling[t] = (csum[t + 1] - csum[start]) / (t + 1 - start)

        non_abstain = ~abstained
        sel_err = float(np.mean(singleton_err[non_abstain])) if np.any(non_abstain) else 0.0

        crit_miscov: float | None = None
        if critical_classes:
            crit_mask = np.isin(y, list(critical_classes))
            if np.any(crit_mask):
                crit_miscov = float(np.mean(~covered[crit_mask]))

        return ConformalStreamResult(
            alpha_target=self.alpha_target,
            gamma=self.gamma,
            empirical_miscoverage=float(np.mean(errs)),
            selective_error_rate=sel_err,
            abstention_rate=float(np.mean(abstained)),
            avg_set_size=float(np.mean(set_sizes)),
            critical_class_miscoverage=crit_miscov,
            covered=covered,
            abstained=abstained,
            set_sizes=set_sizes,
            alpha_trace=alpha_trace,
            rolling_error=rolling,
        )


class MondrianConformalRiskController(AdaptiveConformalRiskController):
    """Class-conditional (Mondrian) conformal: a separate score buffer, threshold and (online) alpha per TRUE class, so each class has its own coverage target.

    Class c is in the set when 1 - p_c <= q_c. A class with few calibration windows has a conformal quantile level ceil((n+1)(1-alpha))/n above 1; its threshold is then 1.0, the class is in EVERY set,
    and every window is flagged as abstained (set size > 1). That is the honest small-sample behaviour (no finite-sample guarantee is available), and it is why the abstention rate is reported beside coverage.
    With frozen=True the calibration buffers and alphas are never updated from the stream (static Mondrian)."""

    def __init__(self, n_classes: int, alpha_target: float = 0.05, gamma: float = 0.01, window_size: int = 250, frozen: bool = False, class_alpha: dict[int, float] | None = None, class_window: dict[int, int] | None = None) -> None:
        super().__init__(alpha_target=alpha_target, gamma=gamma, window_size=window_size, frozen=frozen)
        self.n_classes = int(n_classes)
        self._ctarget = [float((class_alpha or {}).get(c, alpha_target)) for c in range(self.n_classes)]  # per-class miscoverage target
        self._cwin = [int((class_window or {}).get(c, window_size)) for c in range(self.n_classes)]
        self._cscores: list[deque[float]] = [deque(maxlen=self._cwin[c]) for c in range(self.n_classes)]
        self._calpha = list(self._ctarget)

    def warm_start(self, c: int, scores: np.ndarray) -> None:
        """Seed class c's score buffer with non-conformity scores from OTHER subjects (never the target); the target's own certify and stream scores are added after."""
        for s in np.asarray(scores, dtype=np.float64):
            self._cscores[c].append(float(s))

    def calibrate(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> None:
        p = np.asarray(probs_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.int64)
        self._calpha = list(self._ctarget)
        for c in range(self.n_classes):
            for s in (1.0 - p[y == c, c])[-self._cwin[c] :]:
                self._cscores[c].append(float(s))  # appended to whatever warm_start() put there

    def calibration_counts(self) -> list[int]:
        return [len(s) for s in self._cscores]

    def _class_threshold(self, c: int) -> float:
        a = self._calpha[c]
        if a <= 0.0:
            return 1.0
        if a >= 1.0:
            return -1.0
        arr = np.fromiter(self._cscores[c], dtype=np.float64)
        n = len(arr)
        if n == 0:
            return 1.0
        level = np.ceil((n + 1) * (1.0 - a)) / n
        if level > 1.0:
            return 1.0  # too few calibration windows for this alpha: the class is always in the set
        return float(np.quantile(arr, level, method="higher"))

    def predict_set(self, probs_row: np.ndarray) -> tuple[np.ndarray, bool]:
        p = np.asarray(probs_row, dtype=np.float64)
        pred = np.array([c for c in range(self.n_classes) if 1.0 - p[c] <= self._class_threshold(c)], dtype=np.int64)
        if len(pred) == 0:
            return pred, True
        return pred, len(pred) > 1

    def update(self, probs_row: np.ndarray, y_true: int, pred_set: np.ndarray) -> bool:
        y = int(y_true)
        covered = y in pred_set
        if self.frozen:
            return bool(covered)
        err = 0.0 if covered else 1.0
        self._calpha[y] = float(np.clip(self._calpha[y] + self.gamma * (self._ctarget[y] - err), 0.0, 1.0))
        self._cscores[y].append(float(1.0 - probs_row[y]))
        return bool(covered)
