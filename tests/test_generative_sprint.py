import sys

import numpy as np
import pytest
import torch

from recsys_gr.generative import training
from recsys_gr.generative.export import export
from recsys_gr.generative.golden import synthetic
from recsys_gr.generative.hard import select
from recsys_gr.generative.legacy import Legacy
from recsys_gr.generative.model import Generator
from recsys_gr.generative.objective import alignment, mixed_loss, pair_gap
from recsys_gr.generative.search import Trie, large_leaf_rank, rank_leaves
from recsys_gr.generative.training import StratifiedPairs, pair_state, restore_pairs, rng_state, set_rng
from recsys_gr.tokenizer.trie import arrays


def test_resume_device_and_rng_contract(monkeypatch):
    args = training.parser().parse_args(["--device", "cuda", "--steps", "5"])
    rng = rng_state(torch.device("cpu"))
    state = {"config": vars(args).copy(), "bad": 0, "steps": 2, "rng": rng}
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="device type"):
        training.check_resume(state, args, torch.device("cpu"))
    rng["cuda_index"] = 0
    for invalid in [[], [rng["cpu"]], [None, None], [rng["cpu"], torch.empty(0, dtype=torch.uint8)]]:
        rng["cuda"] = invalid
        with pytest.raises(ValueError, match="CUDA RNG"):
            training.check_resume(state, args, torch.device("cuda"))
    rng["cuda"] = [rng["cpu"]] * 2
    training.check_resume(state, args, torch.device("cuda:0"))
    with pytest.raises(ValueError, match="device index"):
        training.check_resume(state, args, torch.device("cuda:1"))
    del rng["cpu"]
    with pytest.raises(ValueError, match="CPU RNG"):
        training.check_resume(state, args, torch.device("cuda"))


def test_alignment_fp32_counts_under_autocast():
    level = torch.arange(1, 4).repeat_interleave(513)
    gap = torch.ones(len(level), requires_grad=True)
    ref = torch.zeros_like(gap)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = alignment(torch.tensor(0.0), gap, ref, level)
    assert all(v.dtype == torch.float32 and not v.requires_grad for v in stats.values())
    assert stats["win_sum"].tolist() == [513.0, 513.0, 513.0]
    loss.backward()
    assert torch.isfinite(gap.grad).all() and gap.grad.abs().sum() > 0


def test_bf16_legacy_isolation():
    torch.manual_seed(102)
    old = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        model = Legacy(k=5, d=32, inner=64, dropout=0.0, hash_size=71).eval()
        h = synthetic(3)
        h["valid"].fill_(True)
        a = torch.tensor([[1, 6]] * 3)
        y = torch.randint(5, (3, 2, 3))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            original = model(h, a, y)
            h["content"][:, 2:] += 10.0
            after = model(h, a, y)
        assert torch.isfinite(original).all() and (original[:, 0] - after[:, 0]).abs().max() < 1e-6
        assert not torch.equal(original[:, 1], after[:, 1])
    finally:
        torch.backends.mha.set_fastpath_enabled(old)


@pytest.mark.parametrize("mode", ["margin", "simpo"])
def test_no_reference(mode):
    model = Legacy(k=5, d=16, inner=32, dropout=0.0, hash_size=71)
    h = synthetic(2)
    win = torch.zeros((2, 1, 3), dtype=torch.long)
    pair = (h, win[..., 0], win, win + 1)
    gap, _ = pair_gap(model, *pair, "full")
    loss, _ = mixed_loss(model, torch.tensor(0.0), None, pair, mode, 1.0, 1.0)
    expected = torch.relu(0.5 - gap) if mode == "margin" else torch.nn.functional.softplus(0.5 - gap / 3)
    torch.testing.assert_close(loss, expected.mean())
    loss.backward()


def test_check_rng_and_pool_resume():
    s = StratifiedPairs(np.arange(12), np.array([[0, 1]] * 10 + [[0, 0]] * 2), 42)
    s.sample(8)
    state = pair_state(s)
    rng = rng_state()
    expected = s.sample(12)
    value = torch.rand(4)
    restore_pairs(s, state)
    set_rng(rng)
    assert np.array_equal(expected, s.sample(12))
    torch.testing.assert_close(value, torch.rand(4), rtol=0, atol=0)
    s.rows[0] = 1000
    with pytest.raises(ValueError):
        restore_pairs(s, state)


def test_hard_uses_closest_without_future_negatives():
    rows = np.array([[0, 1, 1, 2, 0, 0]])
    t = np.array([0, 1, 1, 1, 2])
    acts = np.array([2, 2, 1, 1, 2])
    r = np.array([0, 1, 2, 3, 3])
    sid = np.arange(12).reshape(4, 3)
    z = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], "f4")
    args = rows, np.array([0, 5]), t, r, acts, np.arange(4), z, sid, sid
    assert select(*args, 3)[0][0, 3] == 2
    assert select(*args, 2)[0][0, 3] == 3


def test_export_metadata_and_lock():
    with pytest.raises(PermissionError):
        export("does_not_exist", "test", "x.npz")
    paths = torch.tensor([[[0, 0, 0], [0, 1, 1]]])
    trie = Trie(arrays(np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0]]), 2))
    scores = torch.tensor([[-1.0, -2.0]])
    items, joint, logp, sizes = rank_leaves(
        trie, paths, scores, torch.tensor([[1.0, 0.0]]), torch.eye(3, 2), details=True
    )
    assert torch.equal(logp, torch.where(items == 1, -2.0, -1.0).masked_fill(items < 0, -torch.inf))
    assert torch.equal(sizes, torch.where(items == 1, 1, 2).masked_fill(items < 0, 0))
    assert torch.all(joint <= logp)


@pytest.mark.parametrize(("amp", "stored"), [("off", "fp32"), ("bf16", "bf16")])
def test_export_records_actual_inference_settings(tmp_path, amp, stored):
    from recsys_gr.data.common import read
    from recsys_gr.ranker.cache import load_cache

    meta = {
        "n": 200000,
        "group": "g0",
        "trie_hash": read("tokenizer_sid_report")["200000"]["groups"]["g0"]["trie_hash"],
    }
    ckpt = tmp_path / "g0.pt"
    target = tmp_path / "gen_vb.npz"
    torch.save({"meta": meta, "model": Generator().state_dict()}, ckpt)
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        export(ckpt, "vb", target, batch=2, limit=3, width=4, amp=amp)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    info = load_cache(target, "vb", gen=True)[-1]["inference"]
    assert info == {"amp": stored, "batch": 2, "device": "cpu", "torch": str(torch.__version__)}


def test_skewed_ema_leaf_exact_normalizer():
    torch.manual_seed(11)
    trie = Trie(arrays(np.array([[0, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 1]]), 2))
    paths = torch.tensor([[[0, 0, 0], [0, 1, 1], [1, 0, 0]]] * 3)
    scores = torch.tensor([[-2.0, -1.0, -torch.inf]] * 3)
    user = torch.nn.functional.normalize(torch.randn(3, 16), dim=1)
    catalog = torch.randn(4, 16)
    args = trie, paths, scores, user, catalog, 4, 0.1, True
    expected = rank_leaves(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = large_leaf_rank(*args)
    for x, y in zip(expected, actual, strict=True):
        torch.testing.assert_close(x, y, check_dtype=False)


def test_training_cli_restores_stochastic_steps_and_equal_budget(tmp_path, monkeypatch):
    class Fixture:
        n = 5
        trie_hash = "fixture"
        q = np.array([[u, 1, u, 1, 0] for u in range(5)])
        rank = rid = y = np.arange(5)
        sid = np.array([[0, 0, 0], [1, 1, 1], [0, 2, 3], [2, 1, 0], [3, 3, 3]])

        def anchors(self, rows):
            h = synthetic(len(rows))
            return (
                h,
                (h["valid"].sum(1) - 1)[:, None],
                torch.tensor(self.sid[rows, None]),
                torch.ones(len(rows), 1),
            )

        def common_training_pairs(self, *_):
            return np.array([[0, 0, 0, i] for i in (1, 2, 3, 4)])

        def preference(self, rows):
            h = synthetic(len(rows))
            return (
                h,
                (h["valid"].sum(1) - 1)[:, None],
                torch.tensor(self.sid[rows[:, 2], None]),
                torch.tensor(self.sid[rows[:, 3], None]),
            )

    monkeypatch.setattr(training, "Dataset", lambda *_: Fixture())
    monkeypatch.setattr(
        training, "make_model", lambda _: Generator(k=5, d=16, inner=32, layers=1, hash_size=64)
    )
    monkeypatch.setattr(training, "Predictor", lambda _: object())
    monkeypatch.setattr(training, "validate_vb", lambda *_: 0.0)

    def run(name, steps, *opts):
        path = tmp_path / (name + ".pt")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "training",
                "--batch",
                "2",
                "--accum",
                "2",
                "--pair-batch",
                "4",
                "--warmup",
                "4",
                "--threads",
                "1",
                "--steps",
                str(steps),
                "--output",
                str(path),
                *map(str, opts),
            ],
        )
        training.main()
        return path, torch.load(path, map_location="cpu", weights_only=True)

    state, threads = rng_state(), torch.get_num_threads()
    try:
        full, ce = run("ce", 3)
        part, _ = run("part", 1)
        _, restored = run("resume", 3, "--resume", part)
        args = ["--eval-every", "1", "--patience", "1"]
        stopped, early = run("early", 3, *args)
        assert early["steps"] == 2
        with pytest.raises(ValueError, match="already early-stopped"):
            run("extra", 5, *args, "--resume", stopped)
        assert not (tmp_path / "extra.pt").exists()
        with pytest.raises(ValueError, match="eval_batch"):
            run("different", 3, "--resume", part, "--eval-batch", "1")
        _, eq = run("eq", 3, *args, "--mode", "ce-eq", "--init", full)
        args += ["--mode", "prefix"]
        _, dpo = run("dpo", 3, *args, "--init", full)
        short, _ = run("short", 1, *args, "--init", full)
        _, continued = run("continued", 3, *args, "--resume", short)
        _, extended = run("extended", 4, *args, "--resume", tmp_path / "continued.pt")
        assert extended["steps"] == 4
        assert eq["steps"] == dpo["steps"] == 3
        assert dpo["sampler"]["rng"] == continued["sampler"]["rng"]
        assert dpo["sampler"]["cursors"] == continued["sampler"]["cursors"]
        torch.testing.assert_close(dpo["sampler"]["pools"], continued["sampler"]["pools"])
        for original, restart in ((ce, restored), (dpo, continued)):
            assert original["scheduler"] == restart["scheduler"]
            torch.testing.assert_close(
                original["optimizer"]["state"], restart["optimizer"]["state"], atol=0, rtol=0
            )
            for key in ("model", "metrics", "reference", "cursor"):
                torch.testing.assert_close(original[key], restart[key], atol=0, rtol=0)
            assert torch.equal(original["rng"]["cpu"], restart["rng"]["cpu"])
    finally:
        set_rng(state)
        torch.set_num_threads(threads)
