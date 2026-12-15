"""A self-contained reference bundle for one frozen encoder and one task, and the three-line way to use it.

    head = SteadyStateHead.from_pretrained("listeningpost/steadystate-eeg", subfolder="labram/chb-mit-seizure")
    patch, cert = head.adapt(h_fit, y_fit, h_cert, y_cert, out_path="patch.safetensors")
    guard = head.make_conformal(mondrian=True)

A bundle holds everything a new subject's embeddings need and nothing from outside: the population head (M0), the mean and spread the encoder's output was standardized with, the reference covariance the
anchored patch is pulled toward, and, per class, a summary of out-of-fold conformal scores that seeds the class-conditional controller. It is two files, `config.json` and `model.safetensors`, a few MB at most.
Loading refuses (fails closed) on anything that is not exactly what the config says it is.

No recordings and no per-subject data are in a bundle: only fitted weights and summary statistics of the reference cohort.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .conformal import AdaptiveConformalRiskController, MondrianConformalRiskController
from .gate import CertificationPolicy, CertificationResult, certify_patch, save_patch_safetensors
from .math_core import Refused
from .solver import AnchorStats, FittedPatch, GlobalHead, compute_anchor_stats, fit_anchored_patch, fit_global_head

BUNDLE_SCHEMA = "steadystate-bundle/1"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
WARM_PREFIX = "mondrian_warm_scores_"
STD_FLOOR = 1e-6  # added to the reference spread, exactly as scripts/02_run_benchmark.py does
WARM_POINTS = 250  # the controller keeps the last `window_size` (250) scores of a class, so that is all a bundle needs to carry
WARM_MIN_ROWS = 20  # a class with fewer out-of-fold reference scores than this gets no warm start


def _policy_to_dict(p: CertificationPolicy) -> dict[str, Any]:
    d = asdict(p)
    d["critical_classes"] = list(p.critical_classes)
    return d


def _policy_from_dict(d: dict[str, Any]) -> CertificationPolicy:
    d = dict(d)
    d["critical_classes"] = tuple(int(c) for c in d.get("critical_classes", ()))
    return CertificationPolicy(**d)


def _finite(name: str, a: np.ndarray) -> np.ndarray:
    if not np.isfinite(a).all():
        raise Refused(f"{name} holds a value that is not finite")
    return a


class SteadyStateHead:
    """The reference bundle: population head (M0), standardization statistics, reference covariance and conformal warm-start scores for one encoder and task."""

    def __init__(
        self,
        config: dict[str, Any],
        m0_weight: np.ndarray,
        m0_bias: np.ndarray,
        ref_mean: np.ndarray,
        ref_std: np.ndarray,
        c_anchor: np.ndarray | None = None,
        warm_scores: dict[int, np.ndarray] | None = None,
    ) -> None:
        self.config = dict(config)
        self.m0_weight = np.asarray(m0_weight, dtype=np.float64)
        self.m0_bias = np.asarray(m0_bias, dtype=np.float64)
        self.ref_mean = np.asarray(ref_mean, dtype=np.float64)
        self.ref_std = np.asarray(ref_std, dtype=np.float64)
        self.c_anchor = None if c_anchor is None else np.asarray(c_anchor, dtype=np.float64)
        self.warm_scores = {int(c): np.asarray(s, dtype=np.float64) for c, s in (warm_scores or {}).items()}
        self._validate()

    # ---- what the bundle says it is -------------------------------------------------------------------------------------------------------------

    @property
    def option_keys(self) -> list[str]:
        return list(self.config["option_keys"])

    @property
    def n_classes(self) -> int:
        return len(self.config["option_keys"])

    @property
    def hidden_size(self) -> int:
        return int(self.m0_weight.shape[1])

    @property
    def critical_classes(self) -> tuple[int, ...]:
        return tuple(int(c) for c in self.config.get("critical_classes", ()))

    @property
    def policy(self) -> CertificationPolicy:
        return _policy_from_dict(self.config["default_policy"])

    def _validate(self) -> None:
        c = self.config
        if c.get("schema_version") != BUNDLE_SCHEMA:
            raise Refused(f"unsupported bundle schema {c.get('schema_version')!r}: this version reads {BUNDLE_SCHEMA!r}")
        if c.get("h_norm") != "zscore_l2":
            raise Refused(f"unsupported h_norm {c.get('h_norm')!r}")
        keys = c.get("option_keys")
        if not isinstance(keys, list) or len(keys) < 2 or not all(isinstance(k, str) for k in keys):
            raise Refused("option_keys must be a list of at least two names")
        C, D = len(keys), int(self.m0_weight.shape[1]) if self.m0_weight.ndim == 2 else -1
        if self.m0_weight.shape != (C, D) or D < 1:
            raise Refused(f"m0_weight must be [{C}, D], got {list(self.m0_weight.shape)}")
        if self.m0_bias.shape != (C,):
            raise Refused(f"m0_bias must be [{C}], got {list(self.m0_bias.shape)}")
        for name, v in (("ref_mean", self.ref_mean), ("ref_std", self.ref_std)):
            if v.shape != (D,):
                raise Refused(f"{name} must be [{D}], got {list(v.shape)}")
        if not (self.ref_std > 0).all():
            raise Refused("ref_std must be positive")
        if self.c_anchor is not None and self.c_anchor.shape != (D, D):
            raise Refused(f"c_anchor must be [{D}, {D}], got {list(self.c_anchor.shape)}")
        for name, v in (("m0_weight", self.m0_weight), ("m0_bias", self.m0_bias), ("ref_mean", self.ref_mean), ("ref_std", self.ref_std)):
            _finite(name, v)
        if self.c_anchor is not None:
            _finite("c_anchor", self.c_anchor)
        for k, s in self.warm_scores.items():
            if not 0 <= k < C or s.ndim != 1 or len(s) == 0 or not ((s >= 0) & (s <= 1)).all():
                raise Refused(f"warm scores of class {k} must be a non-empty vector of values in [0, 1]")
        if float(c.get("m0_temperature", 0.0)) <= 0.0:
            raise Refused("m0_temperature must be positive")
        crit = [int(x) for x in c.get("critical_classes", [])]
        if any(not 0 <= x < C for x in crit):
            raise Refused("critical_classes names a class that does not exist")
        _policy_from_dict(c["default_policy"])  # raises on a policy it cannot read

    # ---- building one ---------------------------------------------------------------------------------------------------------------------------

    @classmethod
    def fit_reference(
        cls,
        h_ref: np.ndarray,
        y_ref: np.ndarray,
        subject_ids: Sequence[Any],
        *,
        option_keys: Sequence[str],
        encoder_id: str,
        encoder_sha256: str,
        task: str,
        critical_classes: Sequence[int] = (),
        policy: CertificationPolicy | None = None,
        conformal: dict[str, Any] | None = None,
        license: str = "apache-2.0",
        n_folds: int = 5,
        warm_points: int = WARM_POINTS,
        steadystate_version: str | None = None,
    ) -> "SteadyStateHead":
        """Fit the bundle on a reference cohort: h_ref [N, D] raw encoder outputs, y_ref [N] class indices, subject_ids [N] (one id per row).

        The population head and statistics use every row. The conformal warm-start scores are strictly out of fold: the subjects are split into n_folds groups, each group is scored by a head fitted on the others
        only, so no score comes from a head that saw the subject it scores."""
        h = np.asarray(h_ref, dtype=np.float64)
        y = np.asarray(y_ref, dtype=np.int64)
        sid = np.asarray(subject_ids)
        if h.ndim != 2 or len(y) != len(h) or len(sid) != len(h):
            raise ValueError("h_ref [N, D], y_ref [N] and subject_ids [N] must have the same N")
        keys = list(option_keys)
        C = len(keys)
        crit = tuple(int(c) for c in critical_classes)
        mu = h.mean(0)
        sd = h.std(0) + STD_FLOOR
        hs = (h - mu) / sd
        head = fit_global_head(hs, y, C)
        anchor = compute_anchor_stats(hs)
        # out-of-fold reference scores, folds by subject
        subjects = sorted({str(s) for s in sid})
        fold_of_subject = {s: i % n_folds for i, s in enumerate(subjects)}
        fold = np.array([fold_of_subject[str(s)] for s in sid])
        oof = np.zeros((len(y), C))
        scored = np.zeros(len(y), dtype=bool)  # rows that really got an out-of-fold score (a skipped fold must not leave placeholder zeros that read as a 1.0 warm score)
        for f in range(min(n_folds, len(subjects))):
            tr, te = fold != f, fold == f
            if not te.any() or not tr.any():
                continue
            # standardize with the training folds only: the held-out subjects contribute nothing to the statistics that score them
            mu_f = h[tr].mean(0)
            sd_f = h[tr].std(0) + STD_FLOOR
            oof[te] = fit_global_head((h[tr] - mu_f) / sd_f, y[tr], C).predict_proba((h[te] - mu_f) / sd_f)
            scored[te] = True
        levels = (np.arange(warm_points) + 0.5) / warm_points
        warm: dict[int, np.ndarray] = {}
        for c in range(C):
            scores = 1.0 - oof[(y == c) & scored, c]
            if len(scores) >= WARM_MIN_ROWS:
                warm[c] = np.quantile(scores, levels)
        if steadystate_version is None:
            from . import __version__ as steadystate_version  # type: ignore[no-redef]
        config = {
            "schema_version": BUNDLE_SCHEMA,
            "steadystate_version": steadystate_version,
            "encoder_id": encoder_id,
            "encoder_sha256": encoder_sha256,
            "task": task,
            "option_keys": keys,
            "critical_classes": list(crit),
            "h_norm": "zscore_l2",
            "hidden_size": int(h.shape[1]),
            "m0_temperature": float(head.temperature),
            "n_ref_subjects": len(subjects),
            "n_ref_windows": int(len(y)),
            "n_ref_windows_by_class": [int((y == c).sum()) for c in range(C)],
            "warm_score_points": int(warm_points),
            "default_policy": _policy_to_dict(policy or CertificationPolicy(critical_classes=crit)),
            "default_conformal": {"alpha_target": 0.05, "gamma": 0.01, "window_size": 250, "class_alpha": {}, **(conformal or {})},
            "license": license,
        }
        return cls(config, head.weight, head.bias, mu, sd, anchor.covariance, warm)

    # ---- saving and loading ---------------------------------------------------------------------------------------------------------------------

    def save_pretrained(self, save_dir: str | Path) -> None:
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {
            "m0_weight": torch.tensor(self.m0_weight, dtype=torch.float32),
            "m0_bias": torch.tensor(self.m0_bias, dtype=torch.float32),
            "ref_mean": torch.tensor(self.ref_mean, dtype=torch.float32),
            "ref_std": torch.tensor(self.ref_std, dtype=torch.float32),
        }
        if self.c_anchor is not None:
            tensors["c_anchor"] = torch.tensor(self.c_anchor, dtype=torch.float32)
        for c, s in sorted(self.warm_scores.items()):
            tensors[f"{WARM_PREFIX}{c}"] = torch.tensor(s, dtype=torch.float32)
        (d / CONFIG_FILE).write_text(json.dumps(self.config, indent=2, sort_keys=True) + "\n")
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(d / WEIGHTS_FILE), metadata={"format": BUNDLE_SCHEMA})

    @classmethod
    def from_pretrained(cls, repo_id_or_path: str | Path, *, subfolder: str | None = None, revision: str | None = None) -> "SteadyStateHead":
        """Load from a local folder (when the path exists) or from the Hugging Face Hub. Raises Refused on anything that does not match its config."""
        local = Path(str(repo_id_or_path))
        if local.exists():
            base = local / subfolder if subfolder else local
            config_path, weights_path = base / CONFIG_FILE, base / WEIGHTS_FILE
            if not config_path.is_file() or not weights_path.is_file():
                raise Refused(f"{base} does not hold {CONFIG_FILE} and {WEIGHTS_FILE}")
        else:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:  # pragma: no cover
                raise ImportError("loading from the Hub needs huggingface_hub: pip install huggingface-hub") from exc
            config_path = Path(hf_hub_download(str(repo_id_or_path), CONFIG_FILE, subfolder=subfolder, revision=revision))
            weights_path = Path(hf_hub_download(str(repo_id_or_path), WEIGHTS_FILE, subfolder=subfolder, revision=revision))
        try:
            config = json.loads(config_path.read_text())
            tensors = load_file(str(weights_path))
        except Exception as exc:
            raise Refused(f"invalid bundle: {type(exc).__name__}: {exc}") from exc
        missing = [n for n in ("m0_weight", "m0_bias", "ref_mean", "ref_std") if n not in tensors]
        if missing:
            raise Refused(f"the bundle has no {', '.join(missing)}")
        warm = {int(n[len(WARM_PREFIX):]): tensors[n].numpy() for n in tensors if n.startswith(WARM_PREFIX) and n[len(WARM_PREFIX):].isdigit()}
        c_anchor = tensors["c_anchor"].numpy() if "c_anchor" in tensors else None
        return cls(config, tensors["m0_weight"].numpy(), tensors["m0_bias"].numpy(), tensors["ref_mean"].numpy(), tensors["ref_std"].numpy(), c_anchor, warm)

    # ---- using it -------------------------------------------------------------------------------------------------------------------------------

    def _check_h(self, h: np.ndarray) -> np.ndarray:
        a = np.asarray(h, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.hidden_size:
            raise ValueError(f"h must be [N, {self.hidden_size}] for this bundle, got {list(a.shape)}")
        if not np.isfinite(a).all():
            raise ValueError("h holds a value that is not finite")
        return a

    def standardize(self, h: np.ndarray) -> np.ndarray:
        """(h - ref_mean) / ref_std in float64: the same standardization scripts/02_run_benchmark.py applies."""
        return (self._check_h(h) - self.ref_mean) / self.ref_std

    @property
    def global_head(self) -> GlobalHead:
        return GlobalHead(weight=self.m0_weight, bias=self.m0_bias, temperature=float(self.config["m0_temperature"]), n_classes=self.n_classes)

    def logits(self, h: np.ndarray) -> np.ndarray:
        """M0's option logits for raw h (s_base)."""
        return self.global_head.logits(self.standardize(h))

    def predict_proba(self, h: np.ndarray) -> np.ndarray:
        """M0's option probabilities for raw h: standardize, then the population head."""
        return self.global_head.predict_proba(self.standardize(h))

    def adapt(
        self,
        h_fit: np.ndarray,
        y_fit: np.ndarray,
        h_cert: np.ndarray,
        y_cert: np.ndarray,
        *,
        policy: CertificationPolicy | None = None,
        h_select: np.ndarray | None = None,
        y_select: np.ndarray | None = None,
        out_path: str | Path | None = None,
        subject_id: str = "subject",
    ) -> tuple[FittedPatch, CertificationResult]:
        """Fit an anchored, class-balanced patch on one subject's fit slice and judge it on a later certify slice.

        h_fit / h_cert [N, D] are RAW encoder outputs (the bundle standardizes them). Fit on EARLIER windows and certify on LATER ones: a patch certified on the windows it was fitted on certifies nothing.
        h_select / y_select (optional, between the two in time) choose the solver's hyperparameters; without them the last quarter of the fit slice does.
        out_path: also write the patch as a self-contained patch.safetensors (hNorm zscore_l2: the reference statistics ride inside, so read_patch() standardizes raw h itself). The file records
        whether the patch passed; read_patch() refuses one that did not."""
        pol = policy or self.policy
        hf, hc = self.standardize(h_fit), self.standardize(h_cert)
        yf, yc = np.asarray(y_fit, dtype=np.int64), np.asarray(y_cert, dtype=np.int64)
        head = self.global_head
        anchor = None if self.c_anchor is None else AnchorStats(covariance=self.c_anchor, n_rows=int(self.config.get("n_ref_windows", 0)))
        val: dict[str, Any] = {}
        if h_select is not None and y_select is not None:
            hs = self.standardize(h_select)
            val = {"s_base_val": head.logits(hs), "h_val": hs, "y_val": np.asarray(y_select, dtype=np.int64)}
        patch = fit_anchored_patch(head.logits(hf), hf, yf, self.n_classes, anchor=anchor, critical_classes=pol.critical_classes, **val)
        s_cert = head.logits(hc)
        cert = certify_patch(head.predict_proba(hc), patch.predict_proba(s_cert, hc), yc, self.n_classes, self.option_keys, pol)
        if out_path is not None:
            save_patch_safetensors(
                out_path, patch, cert,
                encoder_id=self.config["encoder_id"], encoder_sha256=self.config["encoder_sha256"],
                option_keys=self.option_keys, subject_id=subject_id, dataset=self.config["task"],
                h_stats=(self.ref_mean, 1.0 / self.ref_std),
            )
        return patch, cert

    def make_conformal(
        self,
        *,
        mondrian: bool = False,
        class_alpha: dict[int, float] | None = None,
        alpha_target: float | None = None,
        gamma: float | None = None,
        window_size: int | None = None,
    ) -> AdaptiveConformalRiskController | MondrianConformalRiskController:
        """An online conformal controller with the bundle's defaults. mondrian=True gives the class-conditional one, seeded from the bundled out-of-fold reference scores (never the subject's own),
        so a class that has only a handful of calibration windows is not always abstained on. Call .calibrate(probs, y) on the subject's certify slice, then .predict_set() / .update() online."""
        d = self.config["default_conformal"]
        a = float(alpha_target if alpha_target is not None else d["alpha_target"])
        g = float(gamma if gamma is not None else d["gamma"])
        w = int(window_size if window_size is not None else d["window_size"])
        if not mondrian:
            return AdaptiveConformalRiskController(alpha_target=a, gamma=g, window_size=w)
        per_class = {int(k): float(v) for k, v in (d.get("class_alpha") or {}).items()}
        per_class.update({int(k): float(v) for k, v in (class_alpha or {}).items()})
        ctrl = MondrianConformalRiskController(self.n_classes, alpha_target=a, gamma=g, window_size=w, class_alpha=per_class)
        for c, scores in self.warm_scores.items():
            ctrl.warm_start(c, scores)
        return ctrl
