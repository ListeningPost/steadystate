"""Optional: candidate text descriptions for a frozen encoder's embeddings, retrieved through a map fitted on a handful of (embedding, text) pairs.

    bridge = HypothesisBridge.fit(h_pairs, text_pairs, pool_mean=mu, pool_std=sd, corpus_texts=texts, corpus_embs=embs, kernel="ridge", gamma=1.0)
    hyps = bridge.hypotheses(h_query, top_k=5)            # per query: [(text, cosine), ...], distinct texts, best first
    context = bridge.format_context(hyps[0])              # plain text for a local language model

The result is a ranked list of HYPOTHESES for a person or a model to weigh, never a finding. Float64 numpy, no torch. The math follows the dual kernel ridge / Gaussian kernel recipe of galilai-group/platonic-reasoning (MIT): standardise on
unlabeled pool statistics, regress centred unit text embeddings on the paired features (scale-invariant ridge: lam = gamma * trace(K) / n), rescale the prediction by the median corpus norm about the corpus mean, retrieve by cosine.
Inputs that are empty, non-finite or mis-shaped raise `Refused`; nothing is guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .math_core import Refused

KERNELS = ("ridge", "rbf")
CONTEXT_HEADER = "Candidate descriptions retrieved through an aligned encoder; they are hypotheses, not certainties"


def _mat(x, name: str, *, min_rows: int = 1) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < min_rows or a.shape[1] < 1:
        raise Refused(f"{name} must be a 2-D array with at least {min_rows} row(s), got shape {a.shape}")
    if not np.isfinite(a).all():
        raise Refused(f"{name} contains non-finite values")
    return a


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T, 0.0)


@dataclass(frozen=True)
class HypothesisBridge:
    kernel: str
    gamma: float
    mu_a: np.ndarray
    sd_a: np.ndarray
    zk: np.ndarray        # [k, D] standardised paired features
    coef: np.ndarray      # [k, E] dual coefficients (K + lam I)^-1 E
    sigma2: float         # RBF bandwidth (unused for the linear kernel)
    mu_text: np.ndarray   # [E] corpus mean
    scale: float          # median centred corpus norm
    texts: tuple[str, ...]
    dirs: np.ndarray      # [n_unique, E] unit centred corpus directions

    @classmethod
    def fit(cls, h_paired, text_embs_paired, *, corpus_texts: Sequence[str], corpus_embs, pool_mean=None, pool_std=None, h_pool=None, kernel: str = "ridge", gamma: float = 1.0) -> "HypothesisBridge":
        if kernel not in KERNELS:
            raise Refused(f"kernel must be one of {KERNELS}, got {kernel!r}")
        if not (np.isfinite(gamma) and gamma > 0):
            raise Refused("gamma must be a positive finite number")
        hp, tp = _mat(h_paired, "h_paired", min_rows=2), _mat(text_embs_paired, "text_embs_paired", min_rows=2)
        if len(hp) != len(tp):
            raise Refused(f"h_paired has {len(hp)} rows but text_embs_paired has {len(tp)}")
        ce = _mat(corpus_embs, "corpus_embs", min_rows=2)
        if len(corpus_texts) != len(ce) or ce.shape[1] != tp.shape[1]:
            raise Refused("corpus_texts and corpus_embs must have one row per text, in the same embedding space as text_embs_paired")
        if h_pool is not None:
            pool = _mat(h_pool, "h_pool", min_rows=2); mu_a, sd_a = pool.mean(0), pool.std(0)
        elif pool_mean is not None and pool_std is not None:
            mu_a, sd_a = np.asarray(pool_mean, np.float64), np.asarray(pool_std, np.float64)
        else:
            raise Refused("give the unlabeled pool statistics: h_pool, or both pool_mean and pool_std")
        if mu_a.shape != (hp.shape[1],) or sd_a.shape != (hp.shape[1],) or not (np.isfinite(mu_a).all() and np.isfinite(sd_a).all()):
            raise Refused("pool statistics must be finite vectors with one value per feature of h_paired")
        if not (sd_a >= 0).all():
            raise Refused("pool standard deviations must be non-negative")
        sd_a = sd_a + 1e-6
        mu_text = ce.mean(0); e = _unit(tp - mu_text); zk = (hp - mu_a) / sd_a
        scale = float(np.median(np.linalg.norm(ce - mu_text, axis=1)))
        if kernel == "ridge":
            k_mat = zk @ zk.T / zk.shape[1]; sigma2 = 1.0
        else:
            d2 = _sqdist(zk, zk); sigma2 = float(np.median(np.sqrt(d2)) ** 2)
            if sigma2 <= 0:
                raise Refused("all paired features are identical; an RBF map cannot be fitted")
            k_mat = np.exp(-d2 / (2.0 * sigma2))
        lam = gamma * np.trace(k_mat) / len(k_mat)
        if not (np.isfinite(lam) and lam > 0):
            raise Refused("the paired features carry no variance (ridge penalty is not positive); the map cannot be fitted")
        try:
            coef = np.linalg.solve(k_mat + lam * np.eye(len(k_mat)), e)
        except np.linalg.LinAlgError as err:
            raise Refused(f"the paired kernel system is singular: {err}") from err
        if not np.isfinite(coef).all():
            raise Refused("the fitted map is not finite")
        first: dict[str, int] = {}
        for i, t in enumerate(corpus_texts):
            first.setdefault(str(t), i)
        dirs = _unit(ce[list(first.values())] - mu_text)
        return cls(kernel, float(gamma), mu_a, sd_a, zk, coef, sigma2, mu_text, scale, tuple(first), dirs)

    def embed(self, h_query) -> np.ndarray:
        """Text-space embeddings predicted for the query features, rescaled about the corpus mean."""
        q = _mat(h_query, "h_query")
        if q.shape[1] != self.zk.shape[1]:
            raise Refused(f"h_query has {q.shape[1]} features, the bridge was fitted on {self.zk.shape[1]}")
        q = (q - self.mu_a) / self.sd_a
        kq = q @ self.zk.T / self.zk.shape[1] if self.kernel == "ridge" else np.exp(-_sqdist(q, self.zk) / (2.0 * self.sigma2))
        return self.mu_text + _unit(kq @ self.coef) * self.scale

    def hypotheses(self, h_query, top_k: int = 5) -> list[list[tuple[str, float]]]:
        """Per query row, the `top_k` distinct corpus texts of highest cosine, best first."""
        if int(top_k) < 1:
            raise Refused("top_k must be at least 1")
        z = _unit(self.embed(h_query) - self.mu_text); sim = z @ self.dirs.T; k = min(int(top_k), len(self.texts))
        order = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        return [[(self.texts[j], float(sim[i, j])) for j in row] for i, row in enumerate(order)]

    @staticmethod
    def format_context(hyps: Sequence[tuple[str, float]], include_scores: bool = True) -> str:
        """One query's hypotheses as plain text, with the uncertainty stated up front."""
        if not len(hyps):
            raise Refused("no hypotheses to format")
        return f"{CONTEXT_HEADER}, most likely first:\n" + "\n".join(f"{i + 1}. " + (f"(similarity {c:.3f}) " if include_scores else "") + t for i, (t, c) in enumerate(hyps))
