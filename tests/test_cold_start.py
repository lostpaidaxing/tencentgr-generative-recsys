import numpy as np
import pytest

from recsys_gr.data.cold_start import arrivals, blend, compare, histories, retrieve_both


def test_arrivals_new_text_vb_only():
    p = np.array([0, 5, 6, 7])
    t = np.array([3, 5, 6, 7, 8, 5, 6])
    r = np.array([1, 1, 2, 3, 4, 4, 1])
    valid = np.array([0, 1, 1, 0, 1], bool)
    first = arrivals(p, t, r, np.array([1, 0, 1]), np.array([-1, -1, 0, -1, -1]), valid, 5, 8)
    assert first[1] == 5 and (first[2:] == np.iinfo("i8").max).all()


def test_exact_two_clocks_against_exhaustive_and_ties():
    rng = np.random.default_rng(19)
    when = np.array([1, 3, 3, 4, 15, 3599, 3600, 3601, 3602, 7200, 7600])
    t = np.array([3603, 1, 2, 7201, 5, 3601, 7600, 9000])
    pool = rng.normal(size=(len(when), 5)).astype("f4")
    pool[2] = pool[1]
    query = rng.normal(size=(len(t), 5)).astype("f4")
    out = retrieve_both(query, t, pool, when, 5, 3, 2)
    for d, delay in enumerate([1, 3600]):
        for i, time in enumerate(t):
            ids = np.flatnonzero(when <= time - delay)
            ordered = ids[np.argsort(-(pool[ids] @ query[i]), kind="stable")][:5]
            assert out[d, i].tolist() == ordered.tolist() + [-1] * (5 - len(ordered))
    later = pool.copy()
    later[when >= 3603] *= 100
    assert np.array_equal(out[:, 0], retrieve_both(query, t, later, when, 5)[:, 0])


def test_mean_strictly_prefix_and_click_priority():
    q = np.array([[0, 2], [1, 5]])
    act = np.array([1, 2, 2, 1, 1, 2])
    z = np.eye(6, dtype="f4")
    result = histories(q, np.array([0, 3, 6]), np.arange(6), act, z)
    np.testing.assert_array_equal(result, np.stack([z[1], z[3] + z[4]]))


def test_short_pool_and_paired_intervals():
    static = np.arange(1, 51)
    dynamic = np.array([[60, 61, -1], [-1, -1, -1]])
    out = blend(static, dynamic, 3)
    assert out[0, -3:].tolist() == [48, 60, 61] and np.array_equal(out[1], static)
    with pytest.raises(ValueError):
        blend(static, dynamic[:, ::-1], 3)
    result = compare(np.array([1, 0, 0], bool), np.array([0, 1, 1], bool))
    assert result["displaced"] == 1 and result["recovered"] == 2
    assert result["delta"] == 1 / 3 and result["ci95"][0] <= 1 / 3 <= result["ci95"][1]
