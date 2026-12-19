import numpy as np
import pytest
import torch

from recsys_gr.generative.anchors import Neighborhood, forbidden
from recsys_gr.generative.batches import Dataset
from recsys_gr.generative.golden import synthetic
from recsys_gr.generative.model import Generator
from recsys_gr.generative.objective import anchor_scores, anchored_prefix_loss, neighborhood_kl
from recsys_gr.generative.search import (
    Trie,
    expand_scored,
    recent_states,
    trace_ancestors,
    trace_stats,
    verifier_pool,
)
from recsys_gr.generative.training import build_schedule
from recsys_gr.tokenizer.trie import arrays


def tiny():
    torch.manual_seed(120)
    return Generator(k=5, d=16, heads=4, inner=32, layers=1, hash_size=64).eval()


def test_schedule():
    assert all(build_schedule(6000, 0, 1)(i) == 1 for i in (0, 1, 5999, 6000))
    f = build_schedule(6000, 0, 0.1)
    assert f(0) == 1 and f(5999) == 0.1 and f(6000) == 0.1
    assert f(1) > f(2100) > f(5998)
    f = build_schedule(6, 2, 0.1)
    assert (f(0), f(1), f(5)) == (0.5, 1, 0.1)
    with pytest.raises(ValueError):
        build_schedule(2, 2, 0.1)


def test_history_masks_before_gather():
    d = Dataset.__new__(Dataset)
    d.n = 2
    d.device = "cpu"
    d.behavior = True
    d.ptr = np.array([0, 4, 6])
    d.rid = np.arange(6)
    d.rank = np.array([1, -1, 99, 0, 0, 0])
    d.sid = np.zeros((2, 3))
    d.gate = np.array([0.0, 0.5])
    d.context = np.ones((2, 64))
    d.content = np.zeros((6, 128))
    d.cat = np.zeros((6, 13))
    d.text = d.act = d.dt = d.ts = np.arange(6)
    x = d.history(np.array([0, 1]), np.array([3, 5]))["behavior"]
    assert x.shape == (2, 3, 64) and (x[0, 0] == 0.5).all()
    assert x[0, 1:].count_nonzero() == x[1].count_nonzero() == 0


def test_zero_behavior_old_checkpoint_and_causal_recent_states():
    model = tiny()
    state = model.state_dict()
    state.pop("behavior_proj.weight")
    model.load_state_dict(state)
    h = synthetic(2)
    h["valid"][:] = True
    h["valid"][0, 1] = False
    h["valid"][1] = False
    a = torch.tensor([3, -1])
    x = model.encode_states(**h)
    h["behavior"] = torch.randn(2, 8, 64)
    torch.testing.assert_close(x, model.encode_states(**h), rtol=0, atol=0)
    model.behavior_proj.weight.data.normal_()
    y = model.encode_states(**h)
    assert not torch.equal(y[0, 3], x[0, 3])
    h["behavior"][:, 4:] += 10
    h["act"][:, 4:] = 0
    r = recent_states(model.encode_states(**h), h["valid"], a)
    torch.testing.assert_close(r["history"][0, -3:], y[0, [0, 2, 3]], atol=1e-6, rtol=0)
    assert r["history_mask"].sum() == 3 and not r["query"][1].any()
    assert r["history"].shape == (2, 31, 16)
    r = recent_states(y[:, :0], h["valid"][:, :0], a)
    assert not r["history"].any()


def test_leaf_masses_invalid_padding_and_trace_matching():
    sid = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 1]])
    trie = Trie(arrays(sid.numpy(), 5))
    paths = torch.tensor([[[1, 0, 1], [0, 0, 0], [4, 4, 4]]])
    lp = torch.tensor([[-2.0, -3.0, -torch.inf]])
    x = expand_scored(trie, paths, lp, torch.ones(1, 2), torch.eye(3, 2))
    torch.testing.assert_close(x["conditional"].exp().sum(-1), torch.tensor([[1.0, 1.0, 0.0]]))
    torch.testing.assert_close(x["joint"].logsumexp(-1), lp)
    assert (x["slots"][~x["valid"]] == -1).all()
    trace = [
        (torch.tensor([[[0], [1]]]), torch.tensor([[-0.1, -0.3]])),
        (paths[:, :2, :2], torch.tensor([[-1.0, -2.0]])),
        (paths, lp),
    ]
    anc = trace_ancestors(trace)
    torch.testing.assert_close(anc[0, 0], torch.tensor([-0.3, -1.0, -2.0]))
    assert anc[0, 2].isneginf().all()
    p = {"slots": torch.tensor([[2, 0, -1]]), "valid": torch.tensor([[True, True, False]])}
    s = trace_stats(trace, p, torch.tensor([[-1, 1]]), sid)
    assert s["path50"] and s["loss50"] and not s["oracle"]
    assert not any(trace_stats(trace, p, torch.tensor([-1]), sid).values())


def test_cached_pools_dedup_complete_and_order():
    sid = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 2, 3]])
    trie = Trie(arrays(sid, 5))
    catalog = torch.ones(4, 128)
    model = tiny()
    h = synthetic(1)
    a = torch.tensor([0])
    cache = {
        "slots": torch.tensor([[1, 0, -1]]),
        "path_logp": torch.tensor([[-1.0, -1.0, -torch.inf]]),
        "scores": torch.tensor([[-2.0, -2.0, -torch.inf]]),
    }
    old = verifier_pool(model, h, a, trie, catalog, pool="C100", cached=cache)
    torch.testing.assert_close(old["slots"], cache["slots"])
    plus = verifier_pool(model, h, a, trie, catalog, pool="C+", cached=cache)
    assert plus["slots"][plus["valid"]].tolist() == [0, 1, 2]
    full = verifier_pool(model, h, a, trie, catalog, width=4)
    assert sorted(full["slots"][full["valid"]].tolist()) == list(range(4))
    assert not any(t.requires_grad for t in full.values())


def test_excludes_beam_aliases_and_all_clicked_leaves():
    sid = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 2], [0, 0, 3], [0, 1, 0], [1, 0, 0]])
    nb = Neighborhood(sid, 5)
    d = Dataset.__new__(Dataset)
    d.n = len(sid)
    d.rank = d.rid = np.arange(7)
    d.act = np.array([1, 2, 1, 1, 1, 1, 2])
    d.ts = np.array([0, 0, 0, 0, 0, 1, 2])
    d.ptr = np.array([0, 7])
    ban = forbidden(d, [0, 0, 1, 2, 0, 0], nb, np.array([0]))
    out, mask = nb.draw(np.array([0]), ban, np.random.default_rng(42))
    assert mask.sum() == 2
    np.testing.assert_array_equal(out[mask], sid[[4, 5]])
    with pytest.raises(ValueError):
        forbidden(d, [0, 0, 1, 2, 2, 0], nb, np.array([0]))


def test_kl_direction_empty_and_reference_detached():
    z = torch.tensor([[1.0, 0.0], [2.0, 1.0], [0.0, 1.0]], requires_grad=True)
    ref = torch.tensor([[0.0, 2.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    mask = torch.tensor([[True, True], [True, False], [False, False]])
    kl, eligible = neighborhood_kl(z, ref, mask)
    torch.testing.assert_close(
        kl, (ref[0].softmax(-1) * (ref[0].log_softmax(-1) - z[0].log_softmax(-1))).sum()
    )
    kl.backward()
    assert ref.grad is None and eligible.sum() == 1 and not z.grad[1:].any()


def test_one_pass_anchored_loss_preserves_dropout_rng():
    m = tiny().train()
    h = synthetic(4)
    pos = torch.zeros(4, 1, 3, dtype=torch.long)
    neg = pos.clone()
    for i, t in enumerate((0, 0, 1, 2)):
        neg[i, 0, t] = 1
    pair = h, h["valid"].sum(1, keepdim=True) - 1, pos, neg
    sid = torch.randint(5, (4, 16, 3))
    mask = torch.ones(4, 16, dtype=torch.bool)
    mask[0] = False
    sid[0] = 0
    gap, _, s = anchor_scores(m, pair, sid)
    calls = []
    hook = m.encoder.register_forward_hook(lambda *args: calls.append(1))
    r = torch.get_rng_state()
    loss, stats = anchored_prefix_loss(m, torch.tensor(0.0), pair, sid, mask, s, gap)
    hook.remove()
    loss.backward()
    assert torch.equal(r, torch.get_rng_state()) and m.training and calls == [1]
    assert stats["kl_skipped"] == 1 and stats["kl_sum"] == 0
    assert loss.item() == pytest.approx(0.3 * np.log(2))
    assert torch.isfinite(m.output[1].weight.grad).all() and m.output[1].weight.grad.norm() > 0


def test_probe_vb_split_identity(monkeypatch):
    from recsys_gr.generative import probe

    q = np.zeros((256, 5), dtype=np.int32)
    q[:, 0] = np.arange(len(q))
    q[:, 4] = 2
    monkeypatch.setattr(probe, "requests", lambda split: (q, None))
    monkeypatch.setattr(probe, "arr", lambda name: q[:, 0])
    dev, _ = probe.development_rows(0)
    other, _ = probe.development_rows(0, "other")
    assert len(dev) + len(other) == len(q)
    assert not np.intersect1d(dev[:, 0], other[:, 0]).size
    sample, _ = probe.development_rows(9)
    assert len(sample) == 9 and np.isin(sample[:, 0], dev[:, 0]).all()
    np.testing.assert_array_equal(sample, probe.development_rows(9)[0])
    with pytest.raises(ValueError):
        probe.development_rows(9, "test")


def test_reference_cache_rejects_stale_payload_and_binding(tmp_path):
    import json

    from recsys_gr.generative.anchors import binding, load_cache
    from recsys_gr.tokenizer.build import digest

    d = Dataset.__new__(Dataset)
    d.n = 5
    d.catalog = np.arange(5)
    d.sid = np.zeros((5, 3), "u1")
    d.trie_hash = "frozen"
    rows = np.zeros((2, 6), "i4")
    out = {
        "sid": np.zeros((2, 16, 3), "i2"),
        "scores": np.zeros((2, 16), "f4"),
        "mask": np.zeros((2, 16), "?"),
        "gap": np.zeros((2, 1), "f4"),
    }
    meta = binding(d, rows, "reference", 42)
    meta["arrays"] = {k: digest(v) for k, v in out.items()}
    path = tmp_path / "anchors.npz"
    np.savez(path, meta=json.dumps(meta), **out)
    load_cache(path, d, rows, "reference", 42)
    for ref, seed, amp in [("other", 42, "off"), ("reference", 77, "off"), ("reference", 42, "bf16")]:
        with pytest.raises(ValueError):
            load_cache(path, d, rows, ref, seed, amp)
    out["gap"][0, 0] = 1
    np.savez(path, meta=json.dumps(meta), **out)
    with pytest.raises(ValueError, match="payload"):
        load_cache(path, d, rows, "reference", 42)


def test_beam_neighborhood_not_positive_centered():
    sid = np.array([[x, y, z] for x in range(4) for y in range(4) for z in range(4)])
    nb = Neighborhood(sid, 4)
    rng = np.random.default_rng(42)
    beam = np.array([16, 32, 48, -1])
    out, mask = nb.draw(beam, [0, 1, 17], rng)
    assert mask.all() and (out[:, 0] != 0).all()
    assert (out[:, 1] == 0).sum() == 8
    keys = out @ np.array([16, 4, 1])
    assert len(np.unique(keys)) == 16 and not np.isin(keys, np.r_[beam, 17]).any()
    assert not nb.draw([-1], [3], rng)[1].any()
