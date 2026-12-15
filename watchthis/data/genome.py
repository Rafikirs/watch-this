"""Download of the MovieLens Tag Genome 2021 (only two of its files are kept)."""
from __future__ import annotations

import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/tag-genome-2021/genome_2021.zip"
KEEP = ("scores/glmer.csv", "raw/metadata.json")


def download(raw_dir: Path) -> Path:
    """Download the archive (1.8 GB), extract scores/glmer.csv and raw/metadata.json, then delete it."""
    import httpx

    print(f"Downloading {URL} (1.8 GB, resumes where it stopped)…")
    raw_dir.mkdir(parents=True, exist_ok=True)
    zpath = raw_dir / "genome_2021.zip"
    for _ in range(20):  # the connection sometimes drops: resume where we stopped
        if _is_zip(zpath):
            break
        try:
            _fetch(zpath)
        except httpx.HTTPError as e:
            print(f"\n  connection lost ({type(e).__name__}), resuming…")
    if not _is_zip(zpath):
        raise SystemExit("Could not download the Tag Genome: run the command again later.")
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith(KEEP):
                z.extract(name, raw_dir)
    zpath.unlink()
    hits = sorted(raw_dir.glob("**/glmer.csv"))
    if not hits:
        raise SystemExit("glmer.csv is missing from the Tag Genome archive.")
    return hits[0]


def _fetch(zpath: Path) -> None:
    import httpx

    have = zpath.stat().st_size if zpath.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    timeout = httpx.Timeout(60.0, connect=30.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client, \
            client.stream("GET", URL, headers=headers) as r:
        if r.status_code == 416:  # already complete
            return
        r.raise_for_status()
        if have and r.status_code != 206:  # the server cannot resume: start again
            have = 0
        total = have + int(r.headers.get("content-length", 0))
        done = have
        with open(zpath, "ab" if have else "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 1e6:7.0f} MB / {total / 1e6:.0f} MB", end="", flush=True)
    print()


def _is_zip(p: Path) -> bool:
    return p.exists() and zipfile.is_zipfile(p)


if __name__ == "__main__":
    from ..config import RAW_DIR

    print(download(RAW_DIR))
