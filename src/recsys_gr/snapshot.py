"""Optional bounded backup of small reports and the selected dense checkpoint."""

import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

GIB = 1024**3


def backup(mount: Path, src: Path, owner: str, *, run="run01", limit=1536 * 1024**2):
    """Write only to an explicitly supplied local mount. Never mount a service."""
    base = mount / "MyDrive"
    dest = base / "recsys_gr_exp" / run
    if (
        not run.isidentifier()
        or not base.is_dir()
        or dest.resolve() != base.resolve() / "recsys_gr_exp" / run
    ):
        raise ValueError("invalid snapshot destination")
    reserve = 5 * GIB + 1024**2
    if shutil.disk_usage(base).free <= reserve:
        return
    marker = dest / "owner.json"
    if not dest.exists():
        dest.mkdir(parents=True)
        with marker.open("x", encoding="utf8") as out:
            json.dump(owner, out)
    if marker.is_symlink() or not marker.is_file() or json.loads(marker.read_text("utf8")) != owner:
        raise ValueError("destination is not this run")

    files = {p.relative_to(src).as_posix().replace("/", "__"): p for p in src.rglob("*.json")}
    files.update({p.name: p for p in src.glob("*.pt") if p.stem in {"din", "mlp", "linear"}})
    weights = list((src / "A").glob("*.pt"))
    if weights:
        ready = src / "A_ready.json"
        selected = (
            src / "A" / Path(json.loads(ready.read_text("utf8"))["checkpoint"]).name
            if ready.is_file()
            else max(weights, key=lambda p: p.stat().st_mtime_ns)
        )
        if selected not in weights:
            raise ValueError("missing selected checkpoint")
        files["dense_latest.pt"] = selected
    for name, path in files.items():
        if name == marker.name or path.is_symlink() or not path.resolve().is_relative_to(src.resolve()):
            continue
        size = path.stat().st_size
        used = sum(p.stat().st_size for p in dest.iterdir() if p.is_file() and not p.is_symlink())
        if used + size > limit or shutil.disk_usage(dest).free < reserve + size:
            continue
        with NamedTemporaryFile(dir=dest, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            shutil.copyfile(path, staging)
            if staging.stat().st_size != size:
                raise OSError("snapshot size changed")
            staging.replace(dest / name)
            if name == "dense_latest.pt":
                staging.write_text(json.dumps(path.name), encoding="utf8")
                staging.replace(dest / "dense_latest_name.json")
        finally:
            staging.unlink(missing_ok=True)
