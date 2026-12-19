import numpy as np
import pytest

from recsys_gr.dense.baselines_b0 import _clicks, graph, replay
from recsys_gr.eval.metrics import paired_bootstrap, preferences, retrieval


def test_metrics():
    pred = np.array([[0, 1, -1], [-1, -1, -1], [2, -1, -1], [1, 0, 2]])
    m, h = retrieval(pred, [1, -1, -1, 0, 1, 2], [2, 1, 1, 2], [0, 5, 52])
    assert h.tolist() == [True, False, False, True]
    assert m["coverage"] == 0.75 and m["in_catalog_hr50"] == 2 / 3
    assert m["full_hr50"] == m["coverage"] * m["in_catalog_hr50"] == 0.5
    assert m["recall50"] == 0.375
    assert m["ndcg10"] == pytest.approx((1 / np.log2(3) + 1.5) / (1 + 1 / np.log2(3)) / 4)
    assert m["in_catalog_buckets"]["4-50"] == {"targets": 2, "hits": 2, "hr50": 1.0}
    assert retrieval(pred, [-1] * 4, [1] * 4, [0, 5, 52])[0]["full_hr50"] == 0
    assert retrieval(np.empty((1, 0), int), [1], [1], [0, 1])[0]["ndcg10"] == 0
    for bad in ([[0, 0]], [[3]], [[-2]]):
        with pytest.raises(ValueError):
            retrieval(bad, [1], [1], [0, 5, 52])


def test_preferences():
    m = preferences([8, 8, 8, 9], [1, 2, 1, 0], [0, 1, 1, 1])
    assert m["win_rate"] == 0.625 and m["gauc"] == pytest.approx(2.5 / 6)
    assert m["tie_rate"] == 0.25


def test_cluster_bootstrap():
    users = [7, 7, 9]
    a = [1, 1, 0]
    b = [0, 0, 1]
    ci = paired_bootstrap(users, a, b)
    assert ci["users"] == 2 and ci["draws"] == 1000 and ci["ci95"] == [-1.0, 1.0]
    assert ci["delta"] == pytest.approx(1 / 3)
    assert paired_bootstrap(users, a, a)["ci95"] == [0, 0]
    assert paired_bootstrap(users, a, b) == ci
    # Both observations must stay together when the same user is drawn twice.
    assert paired_bootstrap([1, 1, 2, 2], [1, 0, 1, 0], [0, 1, 0, 1])["ci95"] == [0, 0]


def test_cf_distinct_and_cutoff():
    p = np.array([0, 5, 7])
    t = np.array([1, 2, 3, 4, 5, 1, 2])
    r = np.array([1, 1, 2, 4, 3, 1, 3])
    a = np.full(len(t), 2)
    rank = np.array([-1, 0, 1, 2, 3])
    ptr, cols, weights = _clicks(p, t, a, r, rank, 5, 3, 7)
    np.testing.assert_allclose(weights, 1 / np.log([4, 3]))
    assert cols.tolist() == [0, 1, 0, 2]
    ids, scores = graph(ptr, cols, weights, 3)
    assert ids[0, :3].tolist() == [2, 1, -1]
    np.testing.assert_allclose(scores[0, :2], weights[::-1] / np.sqrt(2))
    pred, _ = replay(np.array([[0, 2]]), p, a, r, rank, 3, True, ids, scores, np.empty((0, 2), int))
    assert pred[0, :3].tolist() == [2, 1, -1]
