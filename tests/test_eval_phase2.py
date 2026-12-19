import numpy as np
import pytest

from recsys_gr.eval.metrics import bucket_transition, pool_oracle, trace_survival
from recsys_gr.eval.summarize_suite import clustered_delta, compare_runs


def test_transition_excludes_self_and_future():
    # User 0 repeats 3 -> 7 and returns to 3. User 1 also has 3 -> 7.
    # A tied previous click 4 has no support. Later 3 -> 8 is not a training edge.
    ptr = [0, 8, 10, 13]
    ts = [1, 2, 3, 4, 6, 6, 11, 12, 1, 2, 3, 10, 11]
    rid = [3, 7, 3, 7, 3, 4, 7, 8, 3, 7, 4, 3, 8]
    q = np.array([[0, 6, 0, 2, 2], [2, 12, 2, 1, 2]])
    result = bucket_transition(ptr, ts, rid, [2] * len(ts), q, [7, 8, 8], 9)
    assert result["target"].tolist() == [1, 0, 0]
    assert result["bucket"].tolist() == [1, 0]
    rid[9] = 8
    assert bucket_transition(ptr, ts, rid, [2] * len(ts), q, [7, 8, 8], 9)["target"].tolist() == [
        0,
        1,
        1,
    ]


def test_trace_and_oracle():
    sid = np.array([[1, 2, 3], [2, 2, 2]])
    codes = np.broadcast_to(sid[0], (2, 51, 3))
    trace = [(codes[:, :, :l], np.zeros((2, 51))) for l in (1, 2)]
    p = codes.copy()
    p[1, -1] = sid[1]
    trace.append((p, np.broadcast_to(-np.arange(51), (2, 51))))
    items = np.array([[1, -1], [1, -1]])
    targets = np.array([[0, -1], [1, -1]])
    flags = trace_survival(trace, items, targets, sid)
    assert flags["item_only"].tolist() == [False, True]
    assert flags["path_only"].tolist() == [True, False]
    assert flags["path100"].all()
    r = pool_oracle(items, targets)
    assert r["unsupervised"] == 2 and r["no_positive"] == 1
    with pytest.raises(ValueError):
        pool_oracle(np.ones_like(items), targets)


def test_clustered_bootstrap_ratios_and_alignment():
    result = clustered_delta(
        [1, 1, 2], [2, 3, 6], [[1, 2, 0], [1, 1, 0]], [[0, 0, 0]] * 2, denominator=[1, 2, 1]
    )
    assert result["delta"] == pytest.approx(0.625)
    assert result["users"] == 2 and result["draws"] == 10000
    assert result["ci95"] == pytest.approx([0, 5 / 6])
    assert result["per_seed"] == [0.75, 0.5]
    with pytest.raises(ValueError):
        clustered_delta([1, 2], [2, 4], [0, 0], [0, 0], control_users=[2, 1], control_end=[2, 4])
    a = {"uid": [1, 2], "end": [2, 4], "value": [0.0, 1.0], "seed": 42}
    b = {**a, "end": [2, 5]}
    with pytest.raises(ValueError):
        compare_runs([a], [b])
    assert compare_runs([a], [a])["ci95"] == [0, 0]


def test_phase2_stopping_and_cost():
    import runpy
    from pathlib import Path

    mod = runpy.run_path(str(Path(__file__).parents[1] / "scripts/colab/phase2.py"))
    allowance, gate, decisions = (mod[k] for k in ("allowance", "gate", "decisions"))
    assert allowance([0] * 5, 0, 1, 0, 12) == 300
    for actual, cost in ((0, 19), (119, 2), (139, 2)):
        with pytest.raises(PermissionError):
            allowance([0] * 5, 0, cost, actual, 12)
    with pytest.raises(ValueError):
        allowance([0] * 5, 1, float("nan"), 0, 12)
    gate("constant", 42, [], {})
    for job, seed, complete in (
        ("final", 42, []),
        ("verify", 42, []),
        ("verify", 123, [0]),
        ("combine", 42, [0, 1]),
        ("aligned", 123, [0, 1, 2]),
    ):
        with pytest.raises(PermissionError):
            gate(job, seed, complete, {"pilot_ok": True, "pilot100_ok": True})
    ok = {"delta": 0.0005, "ci95": [0.0001, 0.001], "head_low": -0.0009}
    p3 = {k: ok for k in ("gauc", "hr50", "hr100", "hr10")}
    assert decisions({"p3": p3})["all_improved"]
    p3["hr10"] = {"ci95": [-0.0001, 1]}
    assert not decisions({"p3": p3})["p3"]["hr10"]
    assert decisions({"vb_v0": ok, "vb_joint": 0.001, "behavior": ok})["secondary_confirmable"]
    with pytest.raises(SystemExit):
        mod["main"](["run", "--unlock-final-test"])


def test_phase2_meter_and_ledger(monkeypatch, tmp_path):
    import json
    import runpy
    import subprocess
    from pathlib import Path

    mod = runpy.run_path(str(Path(__file__).parents[1] / "scripts/colab/phase2.py"))
    monkeypatch.setenv("PERSIST", str(tmp_path))
    ckpt = tmp_path / "base.pt"
    ckpt.write_bytes(b"base")

    def launch(cmd, check, timeout):
        assert timeout == 300 and check and "test" not in cmd
        assert "generative.training" in cmd[2]
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", launch)
    with pytest.raises(subprocess.TimeoutExpired):
        mod["main"](
            [
                "run",
                "--job",
                "constant",
                "--init",
                str(ckpt),
                "--reserve",
                "1",
                "--actual",
                "0",
                "--rate",
                "12",
            ]
        )
    root = tmp_path / "phase2"
    ledger = json.loads((root / "ledger.json").read_text("utf8"))
    assert ledger["runs"][0]["status"] == "stopped"
    assert not (root / "active.lock").exists()
    with pytest.raises(PermissionError):
        mod["main"](["close"])


def test_calibration_chooses_one_start_and_binds_model(monkeypatch, tmp_path):
    import json
    import runpy
    import subprocess
    from pathlib import Path

    api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/colab/phase2.py"))
    monkeypatch.setenv("PERSIST", str(tmp_path))

    def launch(cmd, check, timeout):
        path = Path(cmd[cmd.index("--output") + 1])
        if path.suffix == ".pt":
            path.write_bytes(b"success")
            path.with_suffix(".probe_12000.json").write_text(
                json.dumps(
                    {
                        "requests_hash": "same",
                        "rates": {"item50": 0.02 if "cosine" in path.name else 0.01},
                    }
                )
            )
        else:
            path.mkdir()

    monkeypatch.setattr(subprocess, "run", launch)
    a = tmp_path / "start.pt"
    a.write_bytes(b"initial")
    b = tmp_path / "other.pt"
    b.write_bytes(b"other")

    def run(job, init):
        api["main"](
            ["run", "--job", job, "--init", str(init), "--actual", "0", "--rate", "12", "--reserve", "1"]
        )

    run("constant", a)
    with pytest.raises(ValueError, match="unmatched"):
        run("cosine", b)
    run("cosine", a)
    api["main"](["close"])
    root = tmp_path / "phase2"
    assert json.loads((root / "ledger.json").read_text("utf8"))["ratio"] == 0.1
    with pytest.raises(ValueError):
        run("oracle", root / "constant-42.pt")
    run("oracle", root / "cosine-42.pt")
    (root / "cosine-42.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        run("verify", root / "cosine-42.pt")
