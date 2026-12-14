"""HypothesisBridge: recovery of a known text, deduplication, fail-closed inputs. Deterministic, a few ms."""
from __future__ import annotations

import numpy as np
import pytest

from steadystate import HypothesisBridge, Refused


def _world(n_text=40, d_text=16, d_h=24, seed=0, nonlinear=False):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(n_text, d_text)); t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = rng.normal(size=(d_text, d_h))
    h = np.tanh(t @ a * 2.0) if nonlinear else t @ a
    texts = [f"statement {i}" for i in range(n_text)]
    return rng, t, h, texts


def _bridge(kernel, nonlinear, gamma=0.01, k=30):
    rng, t, h, texts = _world(nonlinear=nonlinear)
    idx = rng.choice(len(t), k, replace=False)
    return HypothesisBridge.fit(h[idx], t[idx], h_pool=h, corpus_texts=texts, corpus_embs=t, kernel=kernel, gamma=gamma), h, texts


def test_linear_kernel_recovers_the_true_text():
    b, h, texts = _bridge("ridge", False)
    top1 = [hyp[0][0] for hyp in b.hypotheses(h, top_k=3)]
    assert np.mean([a == t for a, t in zip(top1, texts)]) >= 0.9


def test_rbf_kernel_recovers_a_nonlinear_map():
    b, h, texts = _bridge("rbf", True, gamma=0.01, k=36)
    top5 = [t in [x for x, _ in hyp] for t, hyp in zip(texts, b.hypotheses(h, top_k=5))]
    assert np.mean(top5) >= 0.8


def test_hypotheses_are_distinct_and_sorted_even_with_duplicate_corpus_texts():
    rng, t, h, texts = _world(n_text=20)
    texts2 = texts + texts[:5]; t2 = np.concatenate([t, t[:5]])
    b = HypothesisBridge.fit(h[:15], t[:15], h_pool=h, corpus_texts=texts2, corpus_embs=t2, gamma=0.01)
    for hyp in b.hypotheses(h, top_k=10):
        names = [x for x, _ in hyp]; cos = [c for _, c in hyp]
        assert len(set(names)) == len(names) == 10 and cos == sorted(cos, reverse=True)
    assert len(b.texts) == 20


def test_format_context_states_the_uncertainty_and_optionally_the_scores():
    b, h, _ = _bridge("ridge", False)
    hyp = b.hypotheses(h[:1], top_k=2)[0]
    with_scores, bare = b.format_context(hyp), b.format_context(hyp, include_scores=False)
    assert "hypotheses, not certainties" in with_scores and "similarity" in with_scores and "similarity" not in bare
    assert with_scores.count("\n") == 2


def test_fails_closed():
    rng, t, h, texts = _world()
    ok = dict(h_pool=h, corpus_texts=texts, corpus_embs=t)
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:0], t[:0], **ok)                                   # empty pairs
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:5], t[:4], **ok)                                   # length mismatch
    bad = h.copy(); bad[0, 0] = np.nan
    with pytest.raises(Refused):
        HypothesisBridge.fit(bad[:5], t[:5], **ok)                                 # non-finite
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:5], t[:5], corpus_texts=texts, corpus_embs=t)      # no pool statistics
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:5], t[:5], kernel="poly", **ok)
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:5], t[:5], gamma=0.0, **ok)
    with pytest.raises(Refused):
        HypothesisBridge.fit(h[:5], t[:5], h_pool=h, corpus_texts=texts[:-1], corpus_embs=t)
    b = HypothesisBridge.fit(h[:10], t[:10], **ok)
    with pytest.raises(Refused):
        b.hypotheses(h[:, :5])                                                     # wrong feature count
    with pytest.raises(Refused):
        b.hypotheses(np.full((2, h.shape[1]), np.inf))
    with pytest.raises(Refused):
        b.hypotheses(h[:2], top_k=0)
    with pytest.raises(Refused):
        b.format_context([])


def test_pool_spread_and_singular_systems_are_refused_not_raw_errors():
    rng, t, h, texts = _world()
    ok = dict(corpus_texts=texts, corpus_embs=t)
    with pytest.raises(Refused, match="non-negative"):
        HypothesisBridge.fit(h[:5], t[:5], pool_mean=np.zeros(h.shape[1]), pool_std=-np.ones(h.shape[1]), **ok)
    with pytest.raises(Refused, match="variance|penalty"):
        HypothesisBridge.fit(np.tile(h.mean(0), (5, 1)), t[:5], h_pool=h, **ok)  # every paired row sits on the pool mean: the kernel is 0 and the ridge penalty is not positive
