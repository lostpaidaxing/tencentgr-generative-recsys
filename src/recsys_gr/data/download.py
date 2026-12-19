"""Pinned dataset fetcher. Verify LFS SHA256 or git blob against upstream metadata."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests

REV = "4be8735e2a7e9fc11fe7eb2a5e1e06e27c57e453"
REPO = "TAAC2025/TencentGR-1M"
HOSTS = ("https://huggingface.co", "https://hf-mirror.com")
ROOT = Path("data/tencent_gr_1m")
DIRS = (
    "seq/",
    "item_feat/",
    "user_feat/",
    "candidate/",
    "mm_emb/emb_81_32_parquet/",
    "mm_emb/emb_82_1024_parquet/",
)


def allowed(p):
    return (
        PurePosixPath(p).as_posix() == p
        and ".." not in p
        and "\\" not in p
        and ":" not in p
        and (p in ("README.md", ".gitattributes", "indexer.pkl") or p.startswith(DIRS))
    )


def digest(p, entry):
    if not p.exists() or p.stat().st_size != entry["size"]:
        return None
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            sha.update(b)
            if "lfs" not in entry:
                git.update(b)
    if "lfs" in entry:
        ok = sha.hexdigest() == entry["lfs"]["sha256"]
    else:
        ok = git.hexdigest() == entry["blobId"]
    return sha.hexdigest() if ok else None


def metadata():
    cache = ROOT.parent / "taac_manifest.json"
    if not cache.exists():
        for j in range(6):
            try:
                r = requests.get(
                    f"{HOSTS[j % 2]}/api/datasets/{REPO}/revision/{REV}?blobs=true", timeout=25
                )
                if not r.ok:
                    r = requests.get(f"{HOSTS[j % 2]}/api/datasets/{REPO}?blobs=true", timeout=25)
                r.raise_for_status()
                d = r.json()
                if d["sha"] != REV:
                    raise ValueError("revision")
                rows = [x for x in d["siblings"] if allowed(x["rfilename"])]
                if not 11e9 < sum(x["size"] for x in rows) < 13e9:
                    raise ValueError("manifest size")
                cache.write_text(json.dumps({"rev": REV, "files": rows}, indent=2))
                break
            except (requests.RequestException, OSError, KeyError, ValueError) as e:
                print(type(e).__name__, flush=True)
    d = json.loads(cache.read_text())
    if d["rev"] != REV or not all(allowed(x["rfilename"]) for x in d["files"]):
        raise ValueError("manifest")
    return d["files"]


def fetch(e):
    name = e["rfilename"]
    path = ROOT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(path.suffix + ".partial")
    h = digest(path, e)
    if not h:
        for attempt in range(14):
            try:
                if e["size"] == 0:
                    part.touch()
                size = part.stat().st_size if part.exists() else 0
                if size < e["size"]:
                    url = f"{HOSTS[attempt % 2]}/datasets/{REPO}/resolve/{REV}/{quote(name)}"
                    head = {"Range": f"bytes={size}-"} if size else {}
                    with requests.get(url, headers=head, stream=True, timeout=(15, 55)) as r:
                        r.raise_for_status()
                        if r.status_code == 206 and not r.headers.get("Content-Range", "").startswith(
                            f"bytes {size}-"
                        ):
                            raise ValueError("range")
                        with part.open("ab" if r.status_code == 206 else "wb") as f:
                            for b in r.iter_content(1024 * 1024):
                                if f.tell() + len(b) > e["size"]:
                                    raise ValueError("oversize")
                                f.write(b)
                h = digest(part, e)
                if h:
                    part.replace(path)
                    print("OK", name, e["size"], flush=True)
                    break
                if part.stat().st_size >= e["size"]:
                    part.unlink()
                raise ValueError("short/hash")
            except (requests.RequestException, OSError, ValueError) as err:
                print(
                    "retry",
                    attempt,
                    name,
                    type(err).__name__,
                    getattr(getattr(err, "response", None), "status_code", ""),
                    flush=True,
                )
                time.sleep(min(15, 2**attempt))
        if not h:
            raise RuntimeError(name)
    return {"path": name, "bytes": e["size"], "sha256": h}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    c = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    files = metadata()
    files.sort(key=lambda x: next((i for i, d in enumerate(DIRS) if x["rfilename"].startswith(d)), -1))
    print(len(files), sum(x["size"] for x in files), flush=True)
    with ThreadPoolExecutor(c.jobs) as pool:
        results = list(pool.map(fetch, files))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/files.json").write_text(json.dumps({"revision": REV, "files": results}, indent=2))
    print("verified", len(files), flush=True)


if __name__ == "__main__":
    main()
