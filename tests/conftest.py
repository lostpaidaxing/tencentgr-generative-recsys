"""Run the export contract tests without distributing any logged histories."""

import json

import numpy as np
import pytest


@pytest.fixture(scope="session")
def synthetic_exports(tmp_path_factory):
    from recsys_gr.tokenizer.build import digest
    from recsys_gr.tokenizer.trie import arrays, export

    root = tmp_path_factory.mktemp("export_contract")
    data = root / "data/processed"
    sid_root = data / "sid"
    sid_root.mkdir(parents=True)
    (data / "ranker").mkdir()
    (root / "reports").mkdir()
    n = 200_000
    slots = np.arange(n, dtype="i4")
    catalog = slots + 1
    codes = np.stack((slots % 256, slots // 256 % 256, slots // 65536), axis=1).astype("u2")
    np.save(sid_root / "sid_200k_g0.npy", codes)
    trie = export(sid_root, "200k_g0", arrays(codes), digest(catalog))
    meta = {
        "catalog_hash": digest(catalog),
        "groups": {"g0": {"sid_hash": digest(codes), "trie_hash": trie}},
    }
    (root / "reports/tokenizer_sid_report.json").write_text(
        json.dumps({"200000": meta}), encoding="utf8"
    )

    # Six users with two history events and one held-out target each.
    users = np.arange(6, dtype="i4")
    ends = 3 * users + 2
    queries = np.stack((users, ends, users, np.ones_like(users), users // 3 + 1), axis=1)
    for key, values in {
        "catalog": catalog,
        "rank": np.arange(-1, n, dtype="i4"),
        "uid": users + 1,
        "ptr": np.arange(0, 19, 3, dtype="i4"),
        "hist_row": np.arange(1, 19, dtype="i4"),
        "act": np.tile(np.array([1, 2, 2], dtype="i4"), 6),
        "ts": np.arange(18, dtype="i8"),
        "log_dt_bucket": np.ones(18, dtype="i4"),
        "item_cat": np.zeros((n + 1, 13), dtype="i4"),
        "has_text": np.ones(n + 1, dtype=bool),
        "requests": queries,
        "targets": ends + 1,
        "ranker/va_all_requests": queries[:3],
        "ranker/va_all_targets": ends[:3] + 1,
    }.items():
        np.save(data / f"{key}.npy", values)
    content = np.lib.format.open_memmap(
        data / "content_200000.npy", mode="w+", dtype="f2", shape=(n + 1, 128)
    )
    content[catalog, slots % 128] = 1
    content.flush()
    return root


@pytest.fixture(autouse=True)
def export_inputs(request, monkeypatch):
    if request.node.originalname not in {
        "test_ranker_cache",
        "test_inference_metadata",
        "test_generation_adapter",
        "test_export_records_actual_inference_settings",
    }:
        return
    from recsys_gr.data import common
    from recsys_gr.generative import batches, export

    if (common.OUT / "requests.npy").exists():
        return
    root = request.getfixturevalue("synthetic_exports")
    monkeypatch.chdir(root)
    monkeypatch.setattr(common, "OUT", root / "data/processed")
    monkeypatch.setattr(common, "REPORT", root / "reports")
    for module in (batches, export):
        monkeypatch.setattr(module, "ROOT", common.OUT / "sid")
