"""Build a ZIP64 training snapshot from an explicit D1 allowlist, or verify it offline."""

import argparse
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parents[2]
PROFILES = {"fast200k": (200000,), "full": (200000, 500000)}
FIXED = "act catalog counts has_text has_81 hist_row item_cat log_dt_bucket ptr rank rank_val requests targets ts uid user_cat user_multi user_lengths train_target_freq top81 top82"
PER_SIZE = "content z64 logq c g n_a n_b g2m pairs pairs_p95"
MANIFEST = "BUNDLE.json"


def assets(profile):
    root = BASE / "data/processed"
    names = [root / f"{key}.npy" for key in FIXED.split()]
    names.extend(root / "ranker" / f"va_all_{k}.npy" for k in ("requests", "targets"))
    for n in PROFILES[profile]:
        names.extend(root / f"{key}_{n}.npy" for key in PER_SIZE.split())
        names.append(root / f"pca_{n}.npz")
        sid = root / "sid"
        token = f"{n // 1000}k"
        names.append(sid / f"build_{n}.json")
        for group in ("g0", "g1", "g2", "g2m", "g3", "ema82", "ema82_slow", "b81"):
            names.append(sid / f"sid_{token}_{group}.npy")
            names.append(sid / f"trie_{token}_{group}.npz")
            names.append(sid / f"trie_{token}_{group}.json")
        names.extend(
            x
            for x in sid.glob(f"*{token}*")
            if x.name.startswith(("books_", "common_"))
            or x.name.startswith(token)
            and x.suffix == ".json"
        )
    return sorted(set(names))


def code():
    names = [BASE / "pyproject.toml", BASE / "requirements-lock.txt"]
    for folder, exts in [("src/recsys_gr", {".py"}), ("scripts/colab", {".py", ".sh"})]:
        names.extend(x for x in (BASE / folder).rglob("*") if x.suffix in exts)
    names.extend(
        BASE / "reports" / (name + ".json")
        for name in (
            "tokenizer_sid_report",
            "events",
            "pairs",
            "pairs_p95",
            "timeline",
            "samples",
            "validation",
        )
    )
    return sorted(set(names))


def write_files(z, paths):
    entries = {}
    for path in paths:
        key = path.relative_to(BASE).as_posix()
        sha = hashlib.sha256()
        size = 0
        with path.open("rb") as src, z.open(key, "w", force_zip64=True) as dst:
            while block := src.read(4 << 20):
                sha.update(block)
                size += len(block)
                dst.write(block)
        entries[key] = {"bytes": size, "sha256": sha.hexdigest()}
    return entries


def verify(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read(MANIFEST))
        entries = manifest["files"]
        if sorted(z.namelist()) != sorted([*entries, MANIFEST]):
            raise ValueError("incomplete or duplicate archive")
        for name, spec in entries.items():
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or p.as_posix() != name:
                raise ValueError("unsafe path")
            with z.open(name) as f:
                if (
                    z.getinfo(name).file_size != spec["bytes"]
                    or hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]
                ):
                    raise ValueError("checksum mismatch " + name)
    return manifest


def build(profile, root, refresh=False):
    root.mkdir(parents=True, exist_ok=True)
    raw = root / (profile + ".assets")
    stage = root / (profile + ".stage.json")
    path = root / (profile + ".zip")
    start = time.perf_counter()
    paths = assets(profile)
    snapshot = {p.relative_to(BASE).as_posix(): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    if refresh:
        data = json.loads(stage.read_text("utf8"))
        if data["snapshot"] != snapshot:
            raise ValueError("input changed, rebuild without --refresh-code")
    else:
        with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            entries = write_files(z, paths)
        data = {"files": entries, "snapshot": snapshot, "asset_seconds": time.perf_counter() - start}
        stage.write_text(json.dumps(data), encoding="utf8")
    t = time.perf_counter()
    tmp = root / (profile + ".partial")
    shutil.copyfile(raw, tmp)
    with zipfile.ZipFile(tmp, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        entries = {**data["files"], **write_files(z, code())}
        manifest = {"profile": profile, "sizes": PROFILES[profile], "files": entries}
        z.writestr(MANIFEST, json.dumps(manifest, indent=2))
    tmp.replace(path)
    result = {
        "profile": profile,
        "files": len(entries),
        "input_bytes": sum(x["bytes"] for x in entries.values()),
        "bytes": path.stat().st_size,
        "seconds": data["asset_seconds"] + time.perf_counter() - t,
    }
    (root / (profile + ".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result, flush=True)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILES, default="fast200k")
    p.add_argument("--verify", type=Path)
    p.add_argument("--refresh-code", action="store_true")
    a = p.parse_args()
    path = a.verify or build(a.profile, BASE / "work/colab", a.refresh_code)
    info = verify(path)
    print("verified", path, len(info["files"]), flush=True)
