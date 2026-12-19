import xml.etree.ElementTree as ET

import numpy as np

from recsys_gr.data.calibrate import moments
from recsys_gr.data.creatives import clusters, threshold_join
from recsys_gr.data.diagnostics import chart
from recsys_gr.data.preferences import pairs
from recsys_gr.data.timeline import profile, temporal
from recsys_gr.data.verify import check_pairs


def test_projected_join_matches_exhaustive_dot_and_byte_checks():
    raw = np.random.default_rng(72).normal(size=(50, 20))
    raw[1] = raw[0]
    raw[2] = raw[0] * 2.0
    raw[3] = raw[0] + 0.001
    # A match in the projected space alone is insufficient.
    raw[4, :3] = raw[0, :3]
    raw[4, 3:] = -raw[0, 3:]
    same, near, count = threshold_join(raw, np.eye(20)[:, :3])
    norm = raw / np.linalg.norm(raw, axis=1)[:, None]
    truth = np.argwhere(np.triu(norm @ norm.T > 0.9999, 1))
    assert {tuple(e) for e in truth} == {tuple(e) for e in near}
    assert same.tolist() == [[0, 1]]
    assert count > len(truth)
    assert clusters(50, same)["excess"] == 1


def test_chain_components_are_not_cliques():
    result = clusters(6, np.array([[0, 1], [1, 2], [3, 4]]))
    assert (result["clusters"], result["items"], result["largest"]) == (2, 5, 3)
    assert clusters(6, np.empty((0, 2), int))["excess"] == 0


def test_first_prior_exposure_excludes_ties_and_separates_train():
    t = np.array([1, 2, 3, 4, 5, 6, 6, 7, 8, 9])
    r = np.array([1, 1, 1, 1, 1, 2, 2, 1, 1, 1])
    a = np.array([1, 1, 2, 2, 2, 1, 2, 2, 2, 2])
    _, hist, _, c, d, _ = profile(np.array([0, len(t)]), t, r, a, 6, 2)
    assert d.tolist() == [[2, 1], [3, 1], [4, 1], [6, 0], [7, 0], [8, 0]]
    assert hist[2] == 1 and c[1] == 1 and c[2] == 0


def test_full_window_negative_and_guard_are_independent():
    t = np.array([0, 10, 10, 23, 60])
    r = np.array([1, 2, 3, 4, 5])
    a = np.array([1, 1, 2, 1, 2])
    p, salt, rank = np.array([0, len(t)]), np.array([1]), np.arange(6)
    cuts = np.array([50, 55])
    rows, counts = pairs(t, r, a, p, salt, rank, 6, *cuts, 13, 600, 5, False, 61)
    assert counts[0, 0, 7] == 1 and check_pairs(rows, p, t, r, a, salt, cuts, 13, 600)
    assert not check_pairs(rows, p, t, r, a, salt, cuts, 14, 600)
    r[-1] = 2
    assert check_pairs(rows, p, t, r, a, salt, cuts, 13, 600)
    t[-1] = 47
    assert not check_pairs(rows, p, t, r, a, salt, cuts, 13, 600)
    _, counts = pairs(t, r, a, p, salt, rank, 6, *cuts, 13, 600, 5, False, 61)
    assert counts[0, 0, 4] == 1


def test_test_end_is_exclusive():
    t = np.array([51, 56, 56, 60])
    args = (
        t,
        np.arange(4),
        np.array([1, 1, 2, 1]),
        np.array([0, 4]),
        np.array([1]),
        np.arange(4),
        4,
        50,
        55,
    )
    _, ok = pairs(*args, 4, 600, 4, False, 61)
    _, fail = pairs(*args, 5, 600, 4, False, 61)
    assert ok[3, 0, 7] == 1 and fail[3, 0, 5] == 1


def test_temporal_prefix_all_anchors():
    t = np.array([1, 2, 2, 3, 5, 32, 40, 85])
    a = np.array([1, 1, 2, 1, 1, 1, 2, 1])

    def compute(n):
        out = [np.empty(n, int) for _ in range(6)]
        temporal(np.array([0, n]), t[:n], np.ones(n, int), a[:n], 10, 5, *out)
        return np.column_stack(out)

    full = compute(len(t))
    for n in range(1, len(t) + 1):
        np.testing.assert_array_equal(compute(n), full[:n])


def test_catalog_uniform_pca_ignores_non_text_and_future():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [2.0, 3.0], [7.0, 8.0]])
    fit = np.flatnonzero(np.array([True, True, True, False]))
    before = moments(x, fit)
    x[3:] = 1e6
    assert np.allclose(before[0], [0.0, 1 / 3])
    for a, b in zip(before, moments(x, fit)):
        np.testing.assert_array_equal(a, b)


def test_chart_does_not_interpolate_across_missing_bins():
    svg = chart([[0, 12, 0.5, 0.6, 0.3], [2, 1, 0.0, 1.0, 0.0]], 86400)
    ET.fromstring(svg)
    assert " L" not in svg and svg.count("<circle") == 6
