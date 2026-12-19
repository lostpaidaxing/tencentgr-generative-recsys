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
