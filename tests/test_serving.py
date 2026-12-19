import hashlib
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recsys_gr.eval.serving_bench import FAULTS, STAGES, Service, benchmark, verify
from recsys_gr.eval.summarize_suite import interaction
from recsys_gr.ranker.model import merge, rrf
from scripts.colab import bundle_for_colab as bundle
from scripts.colab import pipeline


def mock_service():
    s = Service.__new__(Service)
    s.device = torch.device("cpu")
    s.bf16 = False
    s.w = 0.5
    s.pop = torch.arange(50)
    s.ranker = None
    d = torch.arange(100, 200).view(1, -1)
    g = d + 100
    s.dense = SimpleNamespace(prep=lambda q: (None, torch.ones(1, 1)), predict=lambda h: (d, -d, None))
    s.gen = SimpleNamespace(
        prep=lambda q: {"valid": torch.ones(1, 1, dtype=torch.bool)},
        decode=lambda h: None,
        rank=lambda h: (g, -g),
    )
    s.features = SimpleNamespace(stats=lambda *a: None, forward=lambda *a: torch.arange(200).view(1, -1))
    return s, d, g


def test_fallback():
    q = np.ones((1, 5), dtype="i4")
    s, d, g = mock_service()
    s.dense.ptr = np.zeros(2, dtype="i4")
    mixed = s.run(np.vstack([q, q * 0]))[0]
    assert torch.equal(mixed[1], s.pop) and not torch.equal(mixed[0], s.pop)
    choices = {
        "dense": d[:, :50],
        "gen": g[:, :50],
        "rrf": rrf(merge(d, g), 0.5),
        "popular": s.pop[None],
    }
    for fault, route in FAULTS.items():
        assert torch.equal(s.run(q, fault)[0], choices[route])
    report = benchmark(s, q, 1, warmup=1, runs=3)
    assert report["qps"] > 0 and set(report["percentiles_ms"]) == set(STAGES)

    def fail(*args):
        raise TimeoutError

    s.features.forward = fail
    assert torch.equal(s.run(q)[0], choices["rrf"])
    s.gen.prep = fail
    assert torch.equal(s.run(q)[0], choices["dense"])
    with pytest.raises(RuntimeError, match="degradation"):
        benchmark(s, q, 1, warmup=0, runs=1)
    s.dense.predict = fail
    assert torch.equal(s.run(q)[0], choices["popular"])


def test_lock():
    hashes = {
        k: k
        for k in ("model_hash", "catalog_hash", "trie_hash", "ranker_hash", "dense_hash", "gen_hash")
    }
    verify(hashes, hashes)
    for key in hashes:
        with pytest.raises(ValueError, match=key):
            verify(hashes, {**hashes, key: "changed"})


def test_paired_interaction():
    h = {
        f"B/g{g}-{seed}-{mode}/model": np.array([g == 3 and mode == "prefix", False])
        for g in (0, 3)
        for seed in (42, 123, 2026)
        for mode in ("ce-eq", "prefix")
    }
    result = interaction([1, 2], h)
    assert result["delta"] == 0.5 and result["seed_sd"] == 0 and result["draws"] == 1000
    h.popitem()
    assert interaction([1, 2], h) is None


def test_budget_gate(tmp_path, monkeypatch):
    args = SimpleNamespace(
        steps=10, continue_steps=2, batch=8, accum=1, budget_hours=92, memory_gib=30, accept_slow=False
    )
    monkeypatch.setattr(pipeline, "sizes", lambda: [200000, 500000])
    rows = {
        str(n): {"budget": [10, 2, 8, 1], "estimated_training_hours": 2, "peak_gib": peak}
        for n, peak in [(200000, 10), (500000, 33)]
    }
    for role in ("A", "B"):
        pipeline.atomic(tmp_path / f"calibration_{role}.json", {"elapsed_seconds": 901, "rows": rows})
    with pytest.raises(ValueError, match="15 minutes"):
        pipeline.lock(tmp_path, args)
    args.accept_slow = True
    pipeline.lock(tmp_path, args)
    assert pipeline.read(tmp_path / "locked.json")["n"] == 200000


def test_bundle_verify(tmp_path):
    for k in bundle.PROFILES:
        files = {p.name for p in bundle.assets(k)}
        assert ("content_500000.npy" in files) == (k == "full")
        assert "top82.npy" in files and "va_all_targets.npy" in files
        assert not files & {"emb81.npy", "emb82.npy"}
        assert not any(x.endswith(".parquet") for x in files)
    archive = tmp_path / "t.zip"
    for key, value, ok in [("data.bin", b"x", True), ("data.bin", b"y", False), ("../bad", b"x", False)]:
        info = {"files": {key: {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}}}
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr(bundle.MANIFEST, json.dumps(info))
            z.writestr(key, value)
        if ok:
            assert bundle.verify(archive) == info
        else:
            with pytest.raises(ValueError):
                bundle.verify(archive)


def test_orchestration(tmp_path, monkeypatch):
    assert len(list(pipeline.matrix("A"))) == 11
    assert len(list(pipeline.matrix("B"))) == 33
    args = SimpleNamespace(unlock_final_test=False)
    with pytest.raises(PermissionError):
        pipeline.final(tmp_path, args)
    args.unlock_final_test = True
    args.device = "cpu"
    args.smoke = True
    with pytest.raises(PermissionError):
        pipeline.runtime(args)
    monkeypatch.setattr(pipeline, "selected", lambda *a: None)
    monkeypatch.setattr(pipeline, "export", lambda *a: None)
    monkeypatch.setattr(pipeline, "call", lambda *a: None)
    pipeline.atomic(tmp_path / "freeze.json", {})
    pipeline.final(tmp_path, args)
    with pytest.raises(FileExistsError):
        pipeline.final(tmp_path, args)


def test_non_promotable_and_ema_batch(tmp_path, monkeypatch):
    pipeline.atomic(tmp_path / "B_ready.json", {"checkpoint": "g3-42-prefix.pt"})
    with pytest.raises(ValueError, match="diagnostic"):
        pipeline.selected(tmp_path, "B")
    assert pipeline.FUSION_CANDIDATES["B"] == ("g0-42", "g3-42")
    calls = []
    monkeypatch.setattr(pipeline, "call", lambda *a: calls.append(a))
    for batch, name, expected in [(64, "ema82_30-42", 4), (2, "ema82_30-42", 2), (64, "g3-42", 64)]:
        args = SimpleNamespace(replay_batch=batch, device="cuda", smoke=False)
        pipeline.export("gen", tmp_path / f"{name}.pt", "vb", tmp_path / "vb.npz", args)
        cmd = calls[-1]
        assert cmd[cmd.index("--batch") + 1] == expected


def test_restore_ema(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "data/processed/sid"
    local.mkdir(parents=True)
    files = ["sid_500k_ema82_30.npy", "500k_ema82_30.json", "model_500k_ema82_30.pt"]
    calls = []

    def run(module, *opts):
        calls.append(module)
        if module == "tokenizer.ema":
            for f in files:
                (local / f).write_bytes(f.encode())

    monkeypatch.setattr(pipeline, "call", run)
    pipeline.ema_artifacts(tmp_path, 500000, "cuda")
    for f in files:
        (local / f).write_bytes(b"stale")
    pipeline.ema_artifacts(tmp_path, 500000, "cuda")
    assert calls == ["tokenizer.ema", "tokenizer.compare", "tokenizer.compare"]
    assert all((local / f).read_bytes() == f.encode() for f in files)
    (tmp_path / "ema" / files[2]).write_bytes(b"broken")
    with pytest.raises(ValueError, match="mismatch"):
        pipeline.ema_artifacts(tmp_path, 500000, "cuda")
    (tmp_path / "ema/hashes.json").unlink()
    (tmp_path / "ema82_30-42.pt").touch()
    with pytest.raises(ValueError, match="missing EMA manifest"):
        pipeline.ema_artifacts(tmp_path, 500000, "cuda")
    assert len(calls) == 3
