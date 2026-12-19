from dataclasses import replace

import numpy as np
import pytest
import torch

from recsys_gr.ranker.verifier import (
    FrozenVerifier,
    MatchedDIN,
    VerifierBatch,
    restrict_scores,
    set_mass_loss,
    time_split,
)


def sample():
    torch.manual_seed(42)
    v = torch.tensor([[True, True, True, False], [False] * 4])
    h = torch.tensor([[True, False], [False, False]])
    path = torch.tensor([[-1.0, -1.0, -2.0, -torch.inf], [-torch.inf] * 4])
    codes = torch.randn(2, 4, 64)
    codes[:, 1] = codes[:, 0]
    return VerifierBatch(
        torch.randn(2, 256),
        torch.randn(2, 2, 256),
        h,
        codes,
        torch.randn(2, 4, 128),
        torch.randn(2, 4, 64),
        path,
        path + torch.tensor([0.25, 0.75, 1.0, 1.0]).log(),
        torch.tensor([[2, 2, 1, 0], [0] * 4]),
        torch.zeros(2, 4),
        v,
        torch.tensor([[1, 1, 2, -1], [-1] * 4]),
        torch.tensor([[3, 1, 2, -1], [-1] * 4]),
    )


def test_verifier_heads_and_din():
    b = sample()
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert abs(count(MatchedDIN()) / count(FrozenVerifier()) - 1) < 0.02
    for m in (FrozenVerifier("NBV-proto"), FrozenVerifier("V0"), FrozenVerifier(), MatchedDIN()):
        assert not any(isinstance(x, torch.nn.Embedding) for x in m.modules())
        base = b.path if m.mode == "NBV-proto" else b.joint
        assert torch.equal(m(b), base)
        with torch.no_grad():
            m.head[-1].weight.normal_()
        scores = m(b)
        torch.testing.assert_close(scores, m(b, chunk=1), rtol=2e-5, atol=2e-5)
        if m.mode == "NBV-proto":
            torch.testing.assert_close(scores[0, 0], scores[0, 1])
        else:
            assert scores[0, 0] != scores[0, 1]
        altered = m(replace(b, behavior=None))
        if m.mode != "Vb":
            torch.testing.assert_close(scores, altered)
        else:
            assert not torch.equal(scores, altered)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cold = m(replace(b, history_mask=torch.zeros_like(b.history_mask)))
            assert cold.dtype == torch.float32 and cold[b.valid].isfinite().all()
        set_mass_loss(scores, b.slots == 1, b.valid).backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    with pytest.raises(ValueError, match="duplicate"):
        replace(b, slots=b.slots.clamp_max(2)).check()


def test_mass_mixed_and_no_supervision():
    x = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [-torch.inf] * 3], requires_grad=True)
    pos = torch.tensor([[True, False, True], [True] * 3, [False] * 3])
    loss = set_mass_loss(x, pos, x.isfinite())
    torch.testing.assert_close(loss, x[0].logsumexp(0) - x[0, [0, 2]].logsumexp(0))
    loss.backward()
    assert torch.equal(x.grad[1:], torch.zeros_like(x.grad[1:]))
    empty = set_mass_loss(x[1:], pos[1:], x[1:].isfinite())
    assert empty.item() == 0 and empty.requires_grad
    empty.backward()
    assert x.grad.isfinite().all()


def test_leaf_projections():
    b = sample()
    s = b.joint + torch.tensor([1.0, 0.1, -0.5, 0.0])
    within = restrict_scores(b, s, "within")
    cross = restrict_scores(b, s, "cross")
    for sl in [slice(2), slice(2, 3)]:
        p = b.path[0, sl][0]
        torch.testing.assert_close((within[0, sl] - p).exp().sum(), torch.tensor(1.0))
        torch.testing.assert_close(cross[0, sl].logsumexp(0), s[0, sl].logsumexp(0))
    torch.testing.assert_close(cross[0, 0] - cross[0, 1], b.joint[0, 0] - b.joint[0, 1])
    with pytest.raises(ValueError):
        restrict_scores(replace(b, leaf_size=b.leaf_size + 1), s, "within")


def test_tv_boundary():
    t = np.array([8, 10, 13, 14, 17, 18])
    q = np.array([[0, i, 0, 1, 1] for i in range(1, 5)])
    assert time_split(q, t, [10, 18], "va").tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="Tv"):
        time_split(q, t, [10, 18], "va", assert_selected=True)
    q[:, 4] = 2
    assert time_split(q, t, [10, 18], "vb").tolist() == [False, False, True, True]
    assert time_split(q, t, [10, 18], "vb", "concurrent").all()
    t[1] = t[2]
    with pytest.raises(ValueError):
        time_split(q, t, [10, 18], "vb")


def test_microbatch_equivalence():
    from copy import deepcopy
    from types import SimpleNamespace

    from recsys_gr.ranker.verification import update

    b = sample()
    x = FrozenVerifier()
    y = deepcopy(x)
    source = SimpleNamespace(features=lambda z: z, score=lambda m, z: m(z))
    both = VerifierBatch(**{k: torch.cat((v, v), 0) for k, v in vars(b).items()})
    gold = torch.tensor([[1], [0]])
    ox = torch.optim.SGD(x.parameters(), lr=0.1)
    oy = torch.optim.SGD(y.parameters(), lr=0.1)
    _, n = update(x, ox, source, [(both, gold.repeat(2, 1))])
    _, ny = update(y, oy, source, [(b, gold), (b, gold)])
    assert n == ny == 2
    for u, v in zip(x.parameters(), y.parameters(), strict=True):
        torch.testing.assert_close(u, v)


def test_from_pool_and_tied_codes():
    from recsys_gr.generative.model import Generator
    from recsys_gr.ranker.verifier import from_pool

    b = sample()
    pool = {
        k: getattr(b, k)
        for k in (
            "slots",
            "valid",
            "leaf_id",
            "leaf_size",
            "cosine",
            "query",
            "history",
            "history_mask",
            "joint",
        )
    }
    pool["path_logp"] = b.path
    sid = torch.zeros(4, 3, dtype=torch.long)
    sid[:, 2] = torch.tensor([0, 1, 2, 1])
    content = torch.randn(4, 128, requires_grad=True)
    m = Generator()
    adapted = from_pool(pool, m, sid, content)
    assert not adapted.content.requires_grad and not adapted.sid.requires_grad
    assert adapted.content[~b.valid].abs().sum() == 0
    assert torch.equal(adapted.sid[0, 0], adapted.sid[0, 1])
    assert not torch.equal(adapted.content[0, 0], adapted.content[0, 1])
    with pytest.raises(ValueError):
        from_pool(pool, m, sid[:3], content[:3])


def test_phase2_version_and_cache_lock(tmp_path):
    from recsys_gr.ranker.cache import phase2_requests, save_cache, version_hash

    meta = {"trie_hash": "t", "catalog_hash": "c", "group": "g0", "model_hash": "m", "width": 100}
    assert version_hash({**meta, "phase2": {"seed": 1}}) != version_hash({**meta, "phase2": {"seed": 2}})
    with pytest.raises(PermissionError):
        phase2_requests("test", 0, {})
    path = tmp_path / "phase2" / "gen_vb.npz"
    path.parent.mkdir()
    path.write_bytes(b"frozen")
    with pytest.raises(PermissionError):
        save_cache(path, "vb", 500000, None, None, None, "m", phase2={})
    assert path.read_bytes() == b"frozen"


def test_invalid_history_and_slot():
    b = sample()
    with pytest.raises(ValueError, match="masks"):
        replace(b, history_mask=b.history_mask[0]).check()
    for name in ("history", "query"):
        x = getattr(b, name).clone()
        x[0, 0] = torch.nan
        with pytest.raises(ValueError, match="non-finite"):
            replace(b, **{name: x}).check()
    with pytest.raises(ValueError, match="slot"):
        replace(b, slots=b.slots.masked_fill(~b.valid, -2)).check()


def test_v1_memmap_and_timestamp_guards(tmp_path, monkeypatch):
    from recsys_gr.ranker import cache
    from recsys_gr.ranker.pool_cache import PoolCache

    data = {"uid": np.array([51, 21]), "ts": np.array([3, 8, 9, 12]), "catalog": np.arange(8)}
    monkeypatch.setattr(cache, "arr", lambda key: data[key])
    q = np.array([[0, 1, 0, 1, 2], [1, 3, 1, 1, 2]], dtype="i4")
    monkeypatch.setattr(cache, "phase2_requests", lambda *args: (q, None))
    root = tmp_path / "phase2"
    path = root / "gen_vb.npz"
    config = {"model": "model"}
    slots = np.tile(np.arange(100), (2, 1))
    cache.save_cache(path, "vb", 500000, q, slots, -slots, "gen", phase2=config)
    assert np.array_equal(cache.load_cache(path, "vb")[2]["ts"], [8, 12])
    store = PoolCache(root, "vb", q, config)
    b = sample()
    packed = (
        b.query,
        b.history,
        b.history_mask,
        b.valid,
        b.slots,
        b.joint,
        b.path,
        b.leaf_size,
        b.cosine,
        b.leaf_id,
    )
    store.append(packed)
    with pytest.raises(ValueError, match="incomplete"):
        PoolCache(root, "vb", q, config)
    store.finish({"l1": 1})
    read = PoolCache(root, "vb", q, config)
    assert read.reuse and read.trace == {"l1": 1}
    assert torch.equal(read.tensors()[4], b.slots)
    assert not any((root / "vb" / (key + ".npy")).exists() for key in ("behavior", "sid", "content"))
    with pytest.raises(ValueError, match="generator"):
        PoolCache(root, "vb", q, {"model": "other"})
    data["ts"][1] += 1
    with pytest.raises(ValueError, match="cohort"):
        cache.load_cache(path, "vb")
    with pytest.raises(ValueError, match="cohort"):
        PoolCache(root, "vb", q, config)
    data["ts"][1] -= 1
    with (root / "vb" / "query.npy").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        PoolCache(root, "vb", q, config)


def test_v1_cached_expansion_retains_slot_zero_and_leaf_key():
    from types import SimpleNamespace

    from recsys_gr.generative.search import Trie
    from recsys_gr.ranker.verification import Source
    from recsys_gr.tokenizer.trie import arrays

    class Frozen(torch.nn.Module):
        def encode_states(self, **history):
            return torch.zeros(1, 1, 256)

    src = Source.__new__(Source)
    src.device = torch.device("cpu")
    src.bf16 = False
    sid = np.array([[1, 0, 2], [1, 0, 2], [2, 1, 2]], "i4")
    src.gen = SimpleNamespace(model=Frozen().eval(), trie=Trie(arrays(sid, 4)), content=torch.eye(3))
    hist = {
        "act": torch.tensor([[2]]),
        "content": torch.tensor([[[1.0, 0.0, 0.0]]]),
        "valid": torch.tensor([[True]]),
    }
    cached = {
        "slots": torch.tensor([[-1, 0, -1]]),
        "scores": torch.tensor([[-torch.inf, -1.0, -torch.inf]]),
        "path_logp": torch.tensor([[-torch.inf, -1.0, -torch.inf]]),
    }
    packed, trace = src.pool(hist, {"pool": "C+", "limit_n": None}, cached)
    assert trace is None
    valid = packed[3]
    assert packed[4][valid].tolist() == [0, 1]
    assert packed[-1][valid].tolist() == [18, 18]
    assert packed[7][valid].tolist() == [2, 2]
    assert packed[4][~valid].eq(-1).all()
    assert packed[5][~valid].isneginf().all()
    assert packed[2].sum() == 1 and packed[2][0, -1]
    torch.testing.assert_close(packed[5][valid].logsumexp(0), torch.tensor(-1.0))


def test_din_chunk_recompute_gradients():
    from copy import deepcopy

    b = sample()
    model = MatchedDIN()
    with torch.no_grad():
        model.head[-1].weight.normal_(std=0.01)
    other = deepcopy(model)
    for m, n in ((model, 64), (other, 1)):
        set_mass_loss(m(b, chunk=n), b.slots == 1, b.valid).backward()
    for x, y in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=2e-5, rtol=2e-5)
