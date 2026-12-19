import numpy as np
import pytest
import torch

from recsys_gr.ranker.cache import inference_amp, load_cache, requests, save_cache, verify_amp
from recsys_gr.ranker.model import Normalizer, Ranker, listwise, merge, rrf, statistics


def test_ranker_cache(tmp_path):
    with pytest.raises(PermissionError):
        requests("test")
    q, _ = requests("vb", 2)
    a = np.tile(np.arange(100, dtype="i4"), (2, 1))
    path = tmp_path / "gen.npz"
    save_cache(
        path,
        "vb",
        200000,
        q,
        a,
        -a.astype("f4"),
        "model",
        trie_hash="trie",
        path_logp=-a,
        leaf_size=a + 1,
    )
    assert np.array_equal(load_cache(path, "vb", True)[0], q)
    with np.load(path) as z:
        d = dict(z)
    d["leaf_size"][0, 0] += 1
    np.savez(path, **d)
    with pytest.raises(ValueError, match="version"):
        load_cache(path, "vb", True)
    a[0, 1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        save_cache(path, "vb", 200000, q, a, -a.astype("f4"), "model")


def test_forbid_stale_rankers(tmp_path):
    from recsys_gr.eval.serving_bench import hashes
    from recsys_gr.ranker.cache import file_hash, require_ranker
    from recsys_gr.ranker.training import restore, write_status

    old = tmp_path / "din.pt"
    old.write_bytes(b"previous weights")
    write_status(tmp_path, "training")
    with pytest.raises(RuntimeError, match="incomplete"):
        require_ranker(old)
    write_status(tmp_path, "rrf_only", va_positive=0)
    with pytest.raises(RuntimeError, match="RRF only"):
        hashes(None, None, old)
    with pytest.raises(RuntimeError, match="RRF only"):
        restore(old, {}, "cpu")
    write_status(tmp_path, "ready", va_positive=1, weights={"din.pt": file_hash(old)})
    require_ranker(old)
    old.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="completed run"):
        require_ranker(old)


def test_inference_metadata(tmp_path):
    q, _ = requests("vb", 1)
    path = tmp_path / "dense.npz"
    slots = np.arange(100, dtype="i4")[None, :]
    save_cache(path, "vb", 200000, q, slots, -slots, "dense", amp="off", batch=8, device="cpu")
    meta = load_cache(path, "vb")[-1]
    assert inference_amp({}) is None and inference_amp(meta, {}) == "fp32"
    assert meta["inference"]["batch"] == 8 and meta["inference"]["device"] == "cpu"
    with pytest.raises(ValueError, match="precision"):
        inference_amp(meta, {"inference": {"amp": "bf16"}})
    with pytest.raises(ValueError, match="precision"):
        verify_amp({"amp": "bf16"}, False)
    verify_amp({}, True)


@pytest.mark.parametrize("legacy", [False, True])
def test_generation_adapter(tmp_path, legacy):
    from recsys_gr.data.common import read
    from recsys_gr.generative.export import export as m3_export
    from recsys_gr.generative.legacy import Legacy, make_model
    from recsys_gr.ranker.export import Gen, export

    trie = read("tokenizer_sid_report")["200000"]["groups"]["g0"]["trie_hash"]
    meta = {"n": 200000, "group": "g0", "trie_hash": trie}
    if legacy:
        meta["legacy"] = True
    path = tmp_path / "gen.pt"
    torch.save({"meta": meta, "model": make_model(legacy).state_dict()}, path)
    engine = Gen(path, "cpu", width=4)
    assert isinstance(engine.model, Legacy) == legacy
    assert not engine.model.training
    trace = engine.decode(engine.prep(requests("va", 2)[0]))
    assert not any(t.requires_grad for t in trace)
    del engine
    shared, m3 = tmp_path / "shared.npz", tmp_path / "m3.npz"
    export("gen", path, "va", shared, batch=2, limit=3, width=4)
    m3_export(path, "va_all", m3, batch=2, limit=3, width=4)
    a, b = [load_cache(f, "va", True)[2] for f in (shared, m3)]
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert not a["valid"][:, -1].any()


def test_pool_normalization():
    pool = merge(torch.tensor([[2, 1, -1]]), torch.tensor([[3, 1, -1]]))
    assert rrf(pool, 0.5).tolist() == [[1, 2, 3, -1, -1, -1]]
    for w, first in [(0, 3), (1, 2)]:
        assert rrf(pool, w).tolist() == [[first, 1, -1, -1, -1, -1]]
    score = torch.tensor([[2.0, 1.0, -torch.inf]])
    hist = (torch.tensor([[1, 2, 1]]), torch.tensor([[1, 2, 1]]), torch.tensor([[100, 110, 113]]))
    x = statistics(pool, (score, score), torch.ones(4, 4), hist)
    assert x.shape == (1, 6, 16)
    assert x[0, 0, 8:].tolist() == [1, 1, 1, 1, 1, 2, 0, 0]
    assert x[0, 1, 14].item() == pytest.approx(np.log(4))
    assert x[0, 1, 15] == 1 and not x[0, 3:].any()
    norm = Normalizer()
    with pytest.raises(ValueError):
        norm.fit([], "vb")
    norm.fit([(x, pool[0] >= 0)], "va")
    assert not norm(x)[0, 2, [0, 1, 3]].any()


@pytest.mark.parametrize("mode", ["din", "linear", "mlp"])
def test_bf16_listwise(mode):
    model = Ranker(32, mode, user=True, gate=False, uncertainty=False)
    valid = torch.tensor([[True, True, True], [False, False, False]])
    pos = torch.tensor([[True, True, False], [False, False, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        score = model(
            torch.randn(2, 3, 16),
            valid,
            torch.randn(2, 4, 32),
            torch.ones(2, 4, dtype=torch.bool),
            torch.randn(2, 3, 128),
            torch.full((2, 3, 13), -1),
            (torch.zeros(2, 4, dtype=torch.long), torch.full((2, 4, 3), -1)),
        )
        loss = listwise(score, pos, valid)
    assert torch.allclose(loss, -score[0].log_softmax(-1)[:2].mean())
    score.retain_grad()
    loss.backward()
    assert not score.grad[1].any()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
