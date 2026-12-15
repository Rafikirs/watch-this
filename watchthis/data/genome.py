"""Téléchargement du Tag Genome 2021 de MovieLens (on n'en garde que deux fichiers)."""
from __future__ import annotations

import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/tag-genome-2021/genome_2021.zip"
KEEP = ("scores/glmer.csv", "raw/metadata.json")


def download(raw_dir: Path) -> Path:
    """Télécharge l'archive (1,8 Go), extrait scores/glmer.csv et raw/metadata.json, puis la supprime."""
    import httpx

    raw_dir.mkdir(parents=True, exist_ok=True)
    zpath = raw_dir / "genome_2021.zip"
    if not _is_zip(zpath):
        print(f"Téléchargement de {URL} (1,8 Go) …")
        with httpx.Client(follow_redirects=True, timeout=None) as client, \
                client.stream("GET", URL) as r, open(zpath, "wb") as f:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            done = 0
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total:6.1%}", end="", flush=True)
        print()
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith(KEEP):
                z.extract(name, raw_dir)
    zpath.unlink()
    hits = sorted(raw_dir.glob("**/glmer.csv"))
    if not hits:
        raise SystemExit("glmer.csv absent de l'archive du Tag Genome.")
    return hits[0]


def _is_zip(p: Path) -> bool:
    return p.exists() and zipfile.is_zipfile(p)
