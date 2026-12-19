import hashlib
from pathlib import PureWindowsPath

import numpy as np
import pytest

from recsys_gr.data.calibrate import basis, category_prior, fallback, lookup, moments
from recsys_gr.data.common import hasher
from recsys_gr.data.csid import context, gates
from recsys_gr.data.download import allowed, digest
from recsys_gr.data.events import clean
from recsys_gr.data.preferences import common_pairs, pairs
from recsys_gr.data.reader import read_history, slots
from recsys_gr.data.samples import anchors, coverage
from recsys_gr.data.timeline import catalog, profile, temporal


def fixture():
    return (
        np.array([1, 2, 3, 3, 5, 7, 9, 9, 12, 13], "i8"),
        np.array([1, 2, 2, 3, 4, 1, 2, 3, 5, 6], "i4"),
        np.array([1, 2, 1, 2, 2, 1, 2, 2, 2, 1], "u1"),
        np.array([0, 10], "i8"),
        np.array([1], "u1"),
    )


def test_clean():
    i, t, a, p, d = clean(
        np.array([4, 2, 3, 2, 4]),
        np.array([9, 3, 3, 3, 1]),
        np.array([1, 0, 0, 0, -1]),
        np.array([0, 5]),
    )
    assert list(i) == [2, 3, 4] and d[2] == 1 and d[7] == 1 and list(t) == [3, 3, 9]
    assert list(a) == [0, 0, 1] and list(p) == [0, 3]


def test_group_boundary_and_multi_positive():
    t, r, a, p, s = fixture()
    q, y = anchors(t, a, r, p, s, 3, 12, 10)
    assert q[:, 4].tolist() == [0, 2, 3]
    assert q[1].tolist() == [0, 6, 1, 2, 2] and y.tolist() == [2, 2, 3, 5]
    assert all(t[e - 1] < t[e] for e in q[:, 1])


def test_coverage_no_target_filter():
    t, r, a, p, s = fixture()
    q, y = anchors(t, a, r, p, s, 3, 12, 10)
    d = coverage(q, y, np.arange(7), 3)
    assert d["vb"]["target_rate"] == 0.5 and d["vb"]["request_rate"] == 1
    assert d["test"]["requests"] == 1 and d["test"]["covered"] == 0


def test_two_salts():
    u = np.arange(1, 30001)
    h = hasher("rank_val", u)
    g = hasher("csid_ab", u)
    assert abs(np.corrcoef(h, g)[0, 1]) < 0.03 and (np.bincount(2 * h + g) > 7000).all()
    assert np.array_equal(hasher("rank_val", u[::-1])[::-1], h)


def test_no_future_reaches_train():
    def fingerprint(change):
        t, r, a, p, s = fixture()
        x = np.random.default_rng(7).normal(size=(12, 6)).astype("f4")
        if change:
            r[t >= 7] = 8
            a[t >= 7] = 1
            x[8] += 40
            t[t >= 7] += 20
        counts, *_ = profile(p, t, r, a, 7, 11)
        cat = catalog(counts)
        rank = np.full(12, -1, "i4")
        rank[cat] = np.arange(len(cat))
        stats = context(t, r, a, p, s, rank, len(cat), x, 7)
        return hashlib.sha256(
            b"".join(z.tobytes() for z in [cat, *moments(x, cat), *stats, *gates(*stats).values()])
        ).digest()

    assert fingerprint(False) == fingerprint(True)


def test_bayes_backoff_nonzero_and_shape():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], "f4")
    keys, c = category_prior(x, np.arange(3), np.array([7, 8, 8]), 2)
    np.testing.assert_allclose(c[1], (x[0] + 2 * x.mean(0)) / 3, rtol=1e-6)
    f = fallback(x.mean(0), c, np.eye(2))
    assert np.all(np.linalg.norm(f, axis=1) > 0.99)
    assert lookup(np.array([7, 88, -1]), keys).tolist() == [1, 0, 0]


def test_regularization():
    assert np.isfinite(basis(np.eye(4), np.array([3.0, 2.0, 1.0, 0.0]), 1, 4)).all()


def test_prefix_rle():
    def feat(n):
        out = [np.empty(n, "i4") for _ in range(6)]
        temporal(
            np.array([0, n]),
            np.array([0, 1, 2, 80])[:n],
            np.array([1, 1, 1, 2])[:n],
            np.ones(n, "u1"),
            10,
            2,
            *out,
        )
        return out

    a, b = feat(4), feat(2)
    for x, y in zip(a, b):
        assert np.array_equal(x[:2], y)
    assert a[4].tolist() == [1, 2, 3, 1] and a[1].tolist() == [1, 2, 3, 1]
    assert read_history([0, 4], 0, 2, a[4], True).tolist() == [0]


def test_bounds():
    with pytest.raises(IndexError):
        read_history([0, 2, 4], 1, 1, np.ones(4))
    assert slots([1, 2, 3], np.array([0, -1, 0, 4]), 4).tolist() == [-1, 0, -1]


def test_delayed_purge_and_window_isolation():
    t, r, a, p, s = fixture()

    def run():
        return pairs(t, r, a, p, s, np.arange(7), 7, 8, 12, 1, 3, 10, False)

    # Negative RID 2 had a prior click; replace it with an unrelated exposure.
    r[2] = 6
    assert len(run()[0]) == 1
    r[4] = 6
    assert len(run()[0]) == 0 and run()[1][0, 0, 4] == 1
    r[4] = 4
    r[6] = 6
    assert len(run()[0]) == 1
    t[4:6] = 3
    assert len(run()[0]) == 0


def test_nearby_prefix_excludes_whole_negative_group():
    p, _ = pairs(
        np.array([1, 2, 2, 4, 7]),
        np.array([1, 2, 3, 4, 5]),
        np.array([1, 1, 1, 2, 1]),
        np.array([0, 5]),
        np.array([1]),
        np.arange(6),
        6,
        9,
        10,
        1,
        5,
        10,
        True,
    )
    assert p[0, 1] == 1 and p[0, 5] == 1


def test_sid_intersection():
    z = np.array([[1, 2, 0], [1, 2, 0], [1, 3, 0]])
    other = np.array([[1, 2, 0], [1, 2, 1], [1, 2, 3]])
    ok, lev = common_pairs(np.array([[0, 0, 0, 1], [0, 0, 1, 2]]), np.arange(3), np.arange(3), z, other)
    assert ok.tolist() == [False, True] and lev.tolist() == [[0, 3], [2, 3]]


def test_g2m_eligibility():
    s = np.array([[[2.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 0.0]]])
    o = gates(s, np.full((2, 2), 2), np.zeros(2))
    assert o["m"].tolist() == [True, False]
    assert o["g2m"][1] == o["g"][1] == 0 and 0 < o["g"][0] < o["g2m"][0]


@pytest.mark.parametrize(
    "p",
    [
        "mm_emb/emb_83_3584_parquet/b",
        "mm_emb/emb_84_4096_parquet/a",
        "mm_emb/emb_85_3584_parquet/a",
        "mm_emb/emb_86_3584_parquet/a",
        "seq/../x",
        PureWindowsPath("Z:", "/", "example").as_posix(),
    ],
)
def test_download_boundary(p):
    assert not allowed(p)


def test_verified_digest(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"test")
    e = {"size": 4, "lfs": {"sha256": hashlib.sha256(b"test").hexdigest()}}
    assert digest(f, e)
    f.write_bytes(b"oops")
    assert digest(f, e) is None
