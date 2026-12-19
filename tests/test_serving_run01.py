import json
import shutil

import pytest

from recsys_gr import snapshot


def test_run01_drive_isolated(tmp_path, monkeypatch):
    mount = tmp_path / "drive"
    base = mount / "MyDrive"
    base.mkdir(parents=True)
    personal = base / "keep.txt"
    personal.write_bytes(b"original")
    run = tmp_path / "official"
    (run / "A").mkdir(parents=True)
    (run / "A/B1-42.pt").write_bytes(b"weight")
    (run / "full.zip").write_bytes(b"archive")
    (run / "dense_va.npz").write_bytes(b"large")
    (run / "A_ready.json").write_text(json.dumps({"checkpoint": "B1-42.pt"}))
    dest = base / "recsys_gr_exp/run01"
    usage = shutil.disk_usage(mount)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=5 * snapshot.GIB))
    snapshot.backup(mount, run, "test")
    assert not dest.exists()
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=10 * snapshot.GIB))
    snapshot.backup(mount, run, "test")
    assert {p.name for p in dest.iterdir()} == {
        "owner.json",
        "dense_latest.pt",
        "dense_latest_name.json",
        "A_ready.json",
    }
    assert (dest / "dense_latest.pt").read_bytes() == b"weight"
    (run / "A/B1-42.pt").write_bytes(b"replacement")
    snapshot.backup(mount, run, "test")
    assert (dest / "dense_latest.pt").read_bytes() == b"replacement"
    with pytest.raises(ValueError, match="not this run"):
        snapshot.backup(mount, run, "foreign")
    assert personal.read_bytes() == b"original"


def test_run01_refuse_existing_drive_folder(tmp_path, monkeypatch):
    dest = tmp_path / "MyDrive/recsys_gr_exp/run01"
    dest.mkdir(parents=True)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=10 * snapshot.GIB))
    with pytest.raises(ValueError, match="not this run"):
        snapshot.backup(tmp_path, tmp_path, "new")
    assert not list(dest.iterdir())
