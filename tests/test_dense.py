import numpy as np
import pytest
import torch

from recsys_gr.data.common import OUT
from recsys_gr.dense import DenseRetriever, ItemTower, exact_topk
from recsys_gr.dense.loss import SampledSoftmaxLogQLoss
from recsys_gr.dense.training import FeatureStore, TrainingData, objective


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(16)
        yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("legacy", [True, False])
def test_no_future(legacy):
    model = DenseRetriever(200, legacy=legacy, b2=True, hash_size=512).eval()
    b, l = 4, 17

    def events():
        return (
            [
                torch.randint(-1, 200, (b, l)),
                torch.randn(b, l, 128),
                torch.randint(-1, 9, (b, l, 13)),
                torch.rand(b, l) > 0.2,
                torch.randn(b, l, 64),
            ],
            torch.randint(1, 3, (b, l)),
            torch.randint(32, (b, l)),
            torch.arange(l).expand(b, -1).clone(),
        )

    x, a, d, t = events()
    y, c, e, s = events()
    cut = torch.tensor([1, 5, 10, 15])
    future = torch.arange(l) >= cut[:, None]
    s[future] += 3450
    c[2, 14:] = 0
    for old, new in zip([*x, a, d, t], [*y, c, e, s]):
        new[~future] = old[~future]
    with torch.no_grad():
        orig = model(x, a, d, t)
        alt = model(y, c, e, s)
    assert torch.isfinite(orig).all() and torch.isfinite(alt).all()
    assert (orig[~future] - alt[~future]).abs().max().item() < 1e-6
    assert (orig[future] - alt[future]).abs().max() > 0.001


def test_unknown_and_missing():
    tower = ItemTower(4, b2=True, hash_size=32)
    cat = torch.full((2, 13), -1)
    assert tower.hash_cat(cat).unique().numel() == 13
    assert tower.hash_cat(cat).min() >= 32
    v = tower(torch.tensor([-1, 7]), torch.zeros(2, 128), cat, torch.zeros(2), torch.randn(2, 64))
    torch.testing.assert_close(v[0], v[1])
    assert tower.mlp[0].in_features == 361 and ItemTower(4, hash_size=32).mlp[0].in_features == 297


def test_logq_group_mask_and_hard():
    fn = SampledSoftmaxLogQLoss(torch.tensor([0.1, 0.2, 0.3, 0.4]).log(), 4, 1.0)
    q = torch.ones(1, 1, requires_grad=True)
    y = torch.tensor([[0, 1]])
    pos = torch.tensor([[[1.0], [2.0]]])
    ids = torch.tensor([0, 1, 2, 2])
    neg = torch.tensor([[999.0], [999.0], [0.0], [0.0]])
    v = fn(q, y, pos, ids, neg)
    assert v.item() == pytest.approx(np.log1p(2 / (4 * 0.3) * np.exp([-1.0, -2.0])).mean())
    hard = fn(q, y, pos, ids, neg, torch.tensor([2]), torch.zeros(1, 1))
    assert hard.item() == pytest.approx(np.log1p(np.exp([-1.0, -2.0])).mean())
    pure = fn(q, y, pos, ids[:2], neg[:2])
    assert pure.item() == 0
    (v + hard + pure).backward()
    assert torch.isfinite(q.grad).all()


def test_exact_topk():
    q, v = torch.randn(9, 12), torch.randn(312, 12)
    score, ids = exact_topk(q, v, chunk=29)
    s, i = (q @ v.T).topk(100)
    torch.testing.assert_close(score, s)
    assert torch.equal(ids, i)


@pytest.mark.parametrize("source,margin", [("pairs", 1800), ("pairs_p95", 2417984)])
def test_hard_without_same_second_training_pairs(monkeypatch, source, margin):
    from recsys_gr.dense import training

    fixture = {
        "ptr": [0, 3],
        "hist_row": [1, 2, 3],
        "act": [1, 1, 2],
        "ts": [1, 2, 3],
        "log_dt_bucket": [0, 1, 1],
        "rank": [-1, 0, 1, 2],
        "catalog": [1, 2, 3],
        "targets": [3],
        "logq_3": np.log([1 / 3] * 3),
        "requests": [[0, 2, 0, 1, 0]],
        f"{source}_3": [[0, 1, 2, 1, 0, 1], [0, 1, 2, 1, 2, 0]],
    }
    monkeypatch.setattr(training, "arr", lambda key: np.asarray(fixture[key]))
    monkeypatch.setattr(training, "read", lambda name: {"3": {"margin": margin}})
    data = TrainingData(3, hard=True, pair_source=source)
    assert data.hard_protocol["eligible_groups"] == 0
    assert data.hard_protocol["followup_seconds"] == margin
    *_, y, hard = data.batch([0])
    assert hard.tolist() == [-1] and y.tolist() == [[2]]
    fn = SampledSoftmaxLogQLoss(data.logq, 2)
    args = (torch.ones(1, 3), y, torch.ones(1, 1, 3), torch.tensor([0, 1]), torch.eye(3)[:2])
    torch.testing.assert_close(fn(*args), fn(*args, hard, torch.ones(1, 3)))


@pytest.mark.skipif(not (OUT / "requests.npy").exists(), reason="D1 snapshot required")
def test_real_overfit():
    n = 200000
    data = TrainingData(n, hard=True)
    store = FeatureStore(n)
    users = np.flatnonzero(np.diff(data.indptr) == 1)
    q = data.q[data.indptr[users]]
    slot = data.rank[data.y[q[:, 2]]]
    keep = (q[:, 3] == 1) & (slot >= 0) & (slot < n) & (q[:, 1] - data.p[users] <= 24)
    users = users[keep][np.unique(slot[keep], return_index=True)[1]]
    batch = data.batch(np.random.default_rng(7).choice(users, 128, replace=False))
    rid, a, dt, t, u, anchor, y, _ = batch
    assert len(y) == 128 and torch.all(anchor + 1 == (a > 0).sum(1))
    model = DenseRetriever(n, dim=64, layers=2, hash_size=2048, dropout=0.0)
    criterion = SampledSoftmaxLogQLoss(data.logq)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    # Fixed challenge set includes each of the 128 labels for cross-query discrimination.
    draws = torch.cat((y[:, 0], criterion.sample()[:896]))
    for step in range(60):
        opt.zero_grad(set_to_none=True)
        loss = objective(model, store, criterion, batch, draws)
        if step == 0:
            first = loss.item()
        loss.backward()
        opt.step()
    with torch.no_grad():
        query = model(store.features(rid), a, dt, t)[u, anchor]
        items = model.items(*store.candidates(y[:, 0]))
        acc = ((query @ items.T).argmax(1) == torch.arange(len(y))).float().mean().item()
    print("128 real anchors", first, loss.item(), acc)
    assert loss.item() < first * 0.25 and acc > 0.95


@pytest.mark.skipif(not (OUT / "requests.npy").exists(), reason="D1 snapshot required")
def test_multi_anchor_and_hard():
    data = TrainingData(500000, hard=True)
    hard_ends = data.hard[0][:16]
    users = np.unique(data.q[np.searchsorted(data.q[:, 1], hard_ends), 0])
    batch = data.batch(users[::-1])
    _rid, act, _dt, _t, user, anchor, y, hard = batch
    assert (hard >= 0).sum() >= 16 and len(y) > len(users)
    assert not ((y == hard[:, None]) & (hard[:, None] >= 0)).any()
    for row, u in enumerate(users[::-1]):
        groups = data.q[data.indptr[u] : data.indptr[u + 1]]
        ends = []
        for _, end, start, count, _ in groups:
            slots = data.rank[data.y[start : start + count]]
            if np.any((slots >= 0) & (slots < data.n)):
                ends.append(end - data.p[u] - 1)
        assert anchor[user == row].tolist() == ends
    assert torch.all(act[user, anchor] != 0)
    model = DenseRetriever(data.n, dim=32, layers=1, hash_size=128, b2=True)
    loss = objective(model, FeatureStore(data.n, b2=True), SampledSoftmaxLogQLoss(data.logq), batch)
    loss.backward()
    assert torch.isfinite(loss)
