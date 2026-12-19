import numpy as np
import pytest
import torch

from recsys_gr.eval.blind import claim, oracles, weighted
from recsys_gr.eval.blind_metrics import hits_at
from recsys_gr.eval.metrics import bucket_transition
from recsys_gr.ranker.model import merge, rrf


def test_one_shot(tmp_path):
    for bad in ({}, {"approved": True, "sha256": "b"}, {"approved": False, "sha256": "a"}):
        with pytest.raises(PermissionError):
            claim(tmp_path, "a", bad)
    valid = {"approved": True, "sha256": "a"}
    claim(tmp_path, "a", valid)
    with pytest.raises(FileExistsError):
        claim(tmp_path, "a", valid)


def test_rrf_100_frozen_weights():
    slots = torch.arange(100)[None]
    pool = merge(slots, slots + 50)
    for w in (0.5, 0.8):
        assert torch.equal(weighted(pool, w)[:, :50], rrf(pool, w))


def test_all_three_pools_and_padding():
    slots = torch.arange(104).repeat(4, 1)
    slots[:, 103] = -1
    leaf = slots.clone()
    leaf[:, 101] = leaf[:, 9]
    gold = torch.tensor([[0], [101], [102], [-1]])
    assert torch.stack(oracles(slots, leaf, gold)).int().tolist() == [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
    ]


def test_raw_rank_round_trip():
    x = np.full((2, 100), -1, dtype=int)
    x[1, 99] = 7
    y = np.array([-1, -1, 7])
    ranks, best = hits_at(x, y, np.array([1, 2]))
    assert ranks.tolist() == [0, 0, 100] and best.tolist() == [0, 100]
    x[1, 91] = 7
    with pytest.raises(ValueError):
        hits_at(x, y, np.array([1, 2]))


def test_transfer_cut_and_leave_user_out():
    args = ([0, 4, 6], [1, 2, 5, 8, 1, 2], [10, 11, 10, 11, 10, 11], [2] * 6, [[0, 3, 0, 1, 3]], [11], 4)
    for kw in ({}, {"final_cut": 9}, {"final_cut": 3}):
        with pytest.raises(ValueError):
            bucket_transition(*args, **kw)
    assert bucket_transition(*args, final_cut=8)["target"].tolist() == [1]
