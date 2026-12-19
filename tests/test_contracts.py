import pickle
from io import BytesIO

import numpy as np
import pytest

from recsys_gr.data.audit import IndexReader
from recsys_gr.data.csid import context
from recsys_gr.data.preferences import pairs
from recsys_gr.data.reader import read_history
from recsys_gr.data.samples import target_counts
from recsys_gr.data.timeline import catalog, profile


def test_logq_interleaving():
    q = np.array([[0, 1, 0, 1, 0], [0, 2, 1, 2, 2], [1, 4, 3, 2, 0], [1, 5, 5, 1, 3]])
    y = np.array([2, 4, 4, 2, 1, 4])
    before = target_counts(q, y, np.arange(6), 6)
    assert before.tolist() == [0, 1, 2, 0, 0, 0]
    y[[1, 2, 5]] = 1
    np.testing.assert_array_equal(target_counts(q, y, np.arange(6), 6), before)


def test_exposed_never_clicked_eligible():
    t = np.array([1, 2, 3, 1, 2])
    r = np.array([1, 1, 2, 2, 1])
    a = np.array([2, 2, 1, 1, 2])
    c, *_ = profile(t=np.array(t), r=r, a=a, p=np.array([0, 3, 5]), cut=4, n_items=3)
    assert c[0, 1] == 2 and c[2, 2] == 0 and c[3, 1] == 3
    assert list(catalog(c)) == [1, 2]


def test_leave_one_removes_all_repeats():
    t = np.arange(6)
    r = np.array([1, 1, 2, 3, 2, 3])
    a = np.full(6, 2)
    z = np.eye(4, dtype="f4")
    sums, n, _ = context(
        t, r, a, np.array([0, 4, 6]), np.array([0, 1]), np.array([-1, 0, 1, 2]), 3, z, 6
    )
    np.testing.assert_allclose(sums[0, 0], (z[2] + z[3]) / 2)
    assert n.tolist() == [[1, 1, 1], [0, 1, 1]]


def test_negative_observation_requires_same_fold_followup():
    t = np.array([0, 10, 10, 120])
    r = np.array([1, 2, 3, 4])
    a = np.array([1, 1, 2, 2])
    rows, c = pairs(
        t, r, a, np.array([0, 4]), np.array([0]), np.arange(5), 5, 90, 100, 15, 600, 4, False
    )
    assert not len(rows) and c[0, 0, 6] == 1


def test_folding_keeps_first_and_denominator():
    reps = np.array([1, 2, 3, 1, 1, 2, 1])
    ptr = np.array([0, 4, 7])
    assert list(read_history(ptr, 0, 2, reps, True)) == [0]
    assert list(read_history(ptr, 1, 6, reps, True)) == [4]
    assert list(read_history(ptr, 1, 6, reps)) == [4, 5]


def test_index_disallows_unrelated_globals():
    with pytest.raises(pickle.UnpicklingError):
        IndexReader(BytesIO(pickle.dumps(set.__new__))).load()
