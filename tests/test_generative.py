import numpy as np
import pytest
import torch

from recsys_gr.generative.golden import golden, synthetic
from recsys_gr.generative.model import Generator
from recsys_gr.generative.objective import alignment, group_ce, mixed_loss, pair_gap, reference
from recsys_gr.generative.search import Trie, retrieve, user_mean
from recsys_gr.tokenizer.trie import arrays


def tiny():
    torch.manual_seed(40)
    return Generator(k=5, d=32, heads=4, inner=64, hash_size=127, dropout=0.0).eval()


def test_brute_force_100():
    result = golden()
    assert result["ordered_exact"] == result["all_paths"] == 100
    assert max(result["max_path_error"], result["max_score_error"]) < 1e-5


def test_future_isolation_encoder_decoder_and_leaf():
    m = tiny()
    h = synthetic(3)
    h["valid"].fill_(True)
    h["act"].fill_(2)
    a = torch.tensor([[1, 6], [2, 6], [3, 6]])
    y = torch.randint(5, (3, 2, 3))
    before = m(h, a, y)
    pooled = user_mean(h, a[:, 0])
    changed = {k: v.clone() for k, v in h.items()}
    future = torch.arange(8) > a[:, :1]
    for key, x in changed.items():
        if key not in ("valid", "has_text"):
            x[future] = 0
    changed["ts"][future] = 10000000
    after = m(changed, a, y)
    assert (before[:, 0] - after[:, 0]).abs().max() < 1e-6
    assert (before[:, 1] - after[:, 1]).abs().max() > 1e-4
    torch.testing.assert_close(pooled, user_mean(changed, a[:, 0]))
    h["content"].requires_grad_()
    m(h, a, y)[:, 0].sum().backward()
    assert h["content"].grad[future].count_nonzero() == 0


def test_previous_code_only_and_single_kv_projection():
    m = tiny()
    h = synthetic(3)
    y = torch.randint(5, (3, 1, 3))
    a = torch.zeros((3, 1), dtype=torch.long)
    logits = m(h, a, y)
    y[..., 1] = (y[..., 1] + 1) % 5
    torch.testing.assert_close(logits[:, :, :2], m(h, a, y)[:, :, :2])
    seen = []
    hook = m.kv.register_forward_hook(lambda _, args, out: seen.append(out.shape))
    trie = Trie(arrays(np.array([[0, 1, 3], [0, 1, 3], [4, 4, 0]]), 5))
    items, scores, _ = retrieve(m, h, a[:, 0], trie, torch.randn(3, 128), width=12, topk=6)
    hook.remove()
    assert len(seen) == 1 and seen[0][:2] == (3, 8)
    assert (items[:, :3].sort(1).values == torch.arange(3)).all()
    assert (items[:, 3:] == -1).all() and scores[:, 3:].isneginf().all()


def test_exact_dpo_divergence_and_frozen_reference():
    m = tiny()
    h = synthetic(4)
    a = torch.zeros((4, 1), dtype=torch.long)
    win = torch.zeros((4, 1, 3), dtype=torch.long)
    lose = win.clone()
    lose[:3, 0] = torch.tensor([[1, 1, 1], [0, 2, 1], [0, 0, 3]])
    batch = (h, a, win, lose)
    gap, levels = pair_gap(m, *batch)
    assert levels.squeeze(1).tolist() == [1, 2, 3, 0]
    oracle = m(h, a, win).log_softmax(-1)
    neg = m(h, a, lose).log_softmax(-1)
    delta = oracle[..., 0] - neg.gather(-1, lose[..., None]).squeeze(-1)
    torch.testing.assert_close(delta.sum(-1), pair_gap(m, *batch, mode="full")[0])
    torch.testing.assert_close(delta[torch.arange(3), 0, torch.arange(3)], gap[:3, 0])
    ce = group_ce(m(h, a, win), win)
    ref = reference(m)
    loss, stats = mixed_loss(m, ce, ref, batch, beta=0.1, weight=0.2)
    torch.testing.assert_close(loss, ce + 0.2 * torch.log(torch.tensor(2.0)))
    assert stats["counts"].tolist() == [1, 1, 1]
    loss.backward()
    assert all(p.grad is None for p in ref.parameters())
    assert mixed_loss(m, ce, None, None, "ce-eq")[0] is ce
    with pytest.raises(ValueError):
        mixed_loss(m, ce, m, batch)


def test_invalid_and_weighted_labels():
    logits = torch.randn(2, 3, 3, 5, requires_grad=True)
    sid = torch.zeros((2, 3, 3), dtype=torch.long)
    weight = torch.tensor([[1.0, 0, 0], [0.5, 0.5, 0]])
    ce = group_ce(logits, sid, weight)
    expected = -logits.log_softmax(-1)[..., 0].mean(-1)
    torch.testing.assert_close(ce, (expected[0, 0] + expected[1, :2].mean()) / 2)
    z = torch.zeros(2)
    loss, _ = alignment(ce, z, z, z)
    torch.testing.assert_close(loss, ce)
    loss.backward()
    assert logits.grad[weight == 0].count_nonzero() == 0


def test_strata_and_population_weight():
    from recsys_gr.generative.training import StratifiedPairs

    first = np.array([[0, 1]] * 9 + [[0, 0]])
    stream = StratifiedPairs(np.arange(10), first, seed=42)
    sample = stream.sample(8)
    assert stream.p == 0.1 and (sample == 9).sum() == 2
    assert len(set(sample[:6])) == 6
    gap = torch.tensor([1.0, 1.0, 1.0, -1.0])
    level = torch.tensor([1, 1, 1, 3])
    loss, stats = alignment(torch.tensor(0.0), gap, torch.zeros(4), level, 1.0, 1.0, stream.p)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(-gap[0]) + 0.1)
    assert stats["counts"].tolist() == [3, 0, 1]


def test_no_dpo_dropout_shift():
    m = Generator(k=5, d=32, heads=4, inner=64, hash_size=127, dropout=0.5)
    ref = reference(m)
    h = synthetic(4)
    win = torch.zeros((4, 1, 3), dtype=torch.long)
    batch = (h, win[..., 0], win, win + 1)
    before = torch.random.get_rng_state()
    loss, stats = mixed_loss(m, torch.tensor(0.0), ref, batch)
    assert torch.equal(before, torch.random.get_rng_state()) and m.training
    assert stats["tie_sum"].tolist() == [4, 0, 0]
    assert loss.requires_grad


def test_interleaved_group_batch_and_padding():
    from recsys_gr.generative.batches import Dataset

    d = Dataset.__new__(Dataset)
    d.device = "cpu"
    d.q = np.array([[0, 1, 0, 2, 0], [0, 3, 2, 1, 0], [1, 5, 3, 2, 0], [1, 6, 5, 1, 2]])
    d.ptr = np.array([0, 4, 7])
    d.y = np.array([1, 2, 3, 1, 4, 5])
    d.rank = np.arange(6) - 1
    d.ts = np.arange(7)
    d.sid = np.arange(9).reshape(3, 3)
    d.n = 3
    d.history = lambda users, ends: ends
    end, a, y, w = d.anchors([2, 0, 1])
    assert end.tolist() == [3, 5] and a.tolist() == [[0, 0, 2], [0, 0, 0]]
    assert w.tolist() == [[0.5, 0.5, 1.0], [1.0, 0.0, 0.0]]
    assert y[0].tolist() == d.sid.tolist()
    with pytest.raises(ValueError):
        d.anchors([3])
    with pytest.raises(ValueError):
        d.anchors([-1])
