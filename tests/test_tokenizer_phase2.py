import numpy as np
import pytest

from recsys_gr.tokenizer.diagnostics import leaf_conditional_audit, prefix_pair_rate, token_entropy


def test_entropy_and_pair_rates():
    sid = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0]], "u1")
    np.testing.assert_allclose(token_entropy(sid, [1, 0, 0, 1], k=2), np.log(2))
    np.testing.assert_allclose(token_entropy(sid, k=2)[1:], np.log(2))
    np.testing.assert_allclose(prefix_pair_rate(sid, k=2), [0.5, 1 / 6, 1 / 6])
    with pytest.raises(ValueError):
        token_entropy(sid, np.zeros(4))
    with pytest.raises(ValueError):
        prefix_pair_rate(sid[:1])


def test_true_leaf_audit_includes_singletons_and_fractional_ties():
    sid = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]])
    x = np.eye(3)
    u = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    out = leaf_conditional_audit(sid, x, u, np.arange(3), batch=2)
    np.testing.assert_allclose(out["top1"], [0.5, 1, 1])
    np.testing.assert_allclose(out["nll"], [np.log(2), np.log1p(np.exp(-10)), 0], atol=1e-6)
    assert out["multi_top1"] == 0.75
    with pytest.raises(ValueError):
        leaf_conditional_audit(sid, x, u, np.full(3, -1))
