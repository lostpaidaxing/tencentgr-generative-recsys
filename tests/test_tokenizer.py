import numpy as np
import pytest
import torch

from recsys_gr.tokenizer.balanced import allocate, gate_table, quantize
from recsys_gr.tokenizer.ema import RQVAE
from recsys_gr.tokenizer.report import stats
from recsys_gr.tokenizer.trie import arrays, export, load


def build(z, valid):
    rng = np.random.default_rng(2)
    ctx = rng.normal(size=z.shape).astype("f4")
    ctx /= np.linalg.norm(ctx, axis=1, keepdims=True)
    n = np.ones(len(z), "i4")
    gates = gate_table(n, n, n * 0.1, n * 0.05)
    return {
        name: (sid, book)
        for name, sid, book, _, _ in quantize(z, valid, ctx, gates, k=5, steps=3, leaf_cap=2)
    }


def test_frozen_first_real_only_and_deterministic_refit():
    z = np.random.default_rng(1).normal(size=(80, 8)).astype("f4")
    real = np.arange(len(z)) < 65
    z[~real] = z[0]
    out = build(z, real)
    z[~real] = 10
    other = build(z, real)
    for name, (sid, book) in out.items():
        assert stats(sid, real, 5)["max"] <= 2
        np.testing.assert_array_equal(sid[:, 0], out["g0"][0][:, 0])
        np.testing.assert_array_equal(sid[real], other[name][0][real])
        np.testing.assert_array_equal(book, other[name][1])
    np.testing.assert_array_equal(out["g0"][0], out["g1"][0])
    np.testing.assert_array_equal(out["g0"][1], out["g1"][1])


def test_hard_limit_and_tied_codes():
    a = np.ones((32, 4), "f4")
    labels, spills = allocate(a, a[:4])
    assert np.bincount(labels).tolist() == [8] * 4 and not spills
    with pytest.raises(ValueError, match="capacity"):
        allocate(a, a[:4], np.zeros(32, "i4"), np.zeros((1, 4), "i4"), 1)


def test_trie_masks_slots_and_version(tmp_path):
    t = arrays(np.array([[0, 1, 0], [0, 1, 0], [2, 0, 1]]), 3)
    h = export(tmp_path, "test", t, "catalog")
    assert load(tmp_path, "test", h)["leaf_ptr"].tolist() == [0, 2, 3]
    assert t["trie_L3"].sum() == 2 and not t["trie_L1"][1]
    with pytest.raises(ValueError):
        load(tmp_path, "test", "wrong")
    with pytest.raises(ValueError):
        arrays(np.array([[0, 0, -1]]), 3)


@pytest.mark.parametrize("width", [32, 1024])
def test_ema_update_grad_freeze_and_revival(width):
    torch.manual_seed(22)
    m = RQVAE(width, k=4, dim=8)
    x = torch.nn.functional.normalize(torch.randn(32, width))
    m.initialize(x)
    start = m.books.clone()
    sid, loss, _ = m(x)
    loss.backward()
    assert sid.shape == (32, 3) and not torch.equal(m.books, start)
    assert m.encoder[0].weight.grad.norm() > 0 and m.decoder[0].weight.grad.norm() > 0
    m.hits.zero_()
    assert m.finish_epoch(3, x) == [0] * 3
    assert m.finish_epoch(4, x) == [0] * 3
    assert m.finish_epoch(5, x) == [4] * 3
    m.eval()
    state = {name: b.clone() for name, b in m.named_buffers()}
    m(x)
    for name, b in m.named_buffers():
        torch.testing.assert_close(b, state[name])
    with pytest.raises(RuntimeError):
        m.finish_epoch(6, x)
