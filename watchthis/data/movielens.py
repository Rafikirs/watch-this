"""Téléchargement de MovieLens et construction du catalogue de base."""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW_DIR

DATASETS = {
    "small": ("ml-latest-small", "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"),
    "32m": ("ml-32m", "https://files.grouplens.org/datasets/movielens/ml-32m.zip"),
}

# Genres MovieLens -> clés canoniques utilisées partout dans le projet.
ML_GENRES = {
    "Action": "action", "Adventure": "aventure", "Animation": "animation",
    "Children": "famille", "Comedy": "comedie", "Crime": "crime",
    "Documentary": "documentaire", "Drama": "drame", "Fantasy": "fantastique",
    "Film-Noir": "film-noir", "Horror": "horreur", "Musical": "musical",
    "Mystery": "mystere", "Romance": "romance", "Sci-Fi": "sf",
    "Thriller": "thriller", "War": "guerre", "Western": "western",
}


def download(dataset: str) -> Path:
    """Télécharge et extrait l'archive MovieLens (une seule fois)."""
    import httpx

    folder, url = DATASETS[dataset]
    target = RAW_DIR / folder
    if (target / "movies.csv").exists():
        return target
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement de {url} …")
    buf = io.BytesIO()
    with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        for chunk in r.iter_bytes(1 << 20):
            buf.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / total:6.1%}", end="", flush=True)
    print()
    with zipfile.ZipFile(buf) as z:
        z.extractall(RAW_DIR)
    return target


_YEAR_RE = re.compile(r"\((\d{4})(?:[–-]\d{0,4})?\)\s*$")
_ARTICLE_RE = re.compile(r"^(.*), (The|A|An|Le|La|Les|L'|Il|El|Die|Der|Das)$", re.I)


def _fix_article(t: str) -> str:
    m = _ARTICLE_RE.match(t.strip())
    if not m:
        return t.strip()
    art = m.group(2)
    sep = "" if art.endswith("'") else " "
    return f"{art}{sep}{m.group(1)}"


def parse_title(raw: str) -> tuple[str, list[str], float]:
    """'Dinner Game, The (Dîner de cons, Le) (1998)' -> ('The Dinner Game', ['Le Dîner de cons'], 1998)."""
    raw = raw.strip()
    year = np.nan
    m = _YEAR_RE.search(raw)
    if m:
        year = float(m.group(1))
        raw = raw[: m.start()].strip()
    alts = []
    # titres alternatifs entre parenthèses à la fin (éventuellement plusieurs)
    while raw.endswith(")") and "(" in raw:
        i = raw.rfind("(")
        inner = raw[i + 1 : -1].strip()
        raw = raw[:i].strip()
        inner = re.sub(r"^a\.k\.a\.\s*", "", inner, flags=re.I)
        if inner:
            alts.insert(0, _fix_article(inner))
    return _fix_article(raw), alts, year


def load_movielens(folder: Path, min_ratings: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (catalogue, notes) filtrés sur les films ayant au moins `min_ratings` notes."""
    print("Lecture des notes MovieLens …")
    ratings = pd.read_csv(
        folder / "ratings.csv",
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
    )
    movies = pd.read_csv(folder / "movies.csv")
    links = pd.read_csv(folder / "links.csv", dtype={"imdbId": str})

    stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
    keep = stats.index[stats["count"] >= min_ratings]
    movies = movies[movies.movieId.isin(keep)].copy()
    ratings = ratings[ratings.movieId.isin(keep)].reset_index(drop=True)

    parsed = movies.title.map(parse_title)
    movies["title"] = parsed.map(lambda p: p[0])
    movies["alt_titles"] = parsed.map(lambda p: p[1])
    movies["year"] = parsed.map(lambda p: p[2])
    movies["genres"] = movies.genres.map(
        lambda g: sorted({ML_GENRES[x] for x in g.split("|") if x in ML_GENRES})
    )
    movies = movies.merge(links, on="movieId", how="left")
    movies["n_ratings"] = movies.movieId.map(stats["count"]).astype(int)
    movies["mean_rating"] = movies.movieId.map(stats["mean"]).astype(float)

    tags_path = folder / "tags.csv"
    if tags_path.exists():
        tags = pd.read_csv(tags_path, usecols=["movieId", "tag"])
        tags = tags[tags.movieId.isin(keep)].dropna()
        tags["tag"] = tags.tag.astype(str).str.lower().str.strip()
        counts = tags.groupby(["movieId", "tag"]).size().reset_index(name="n")
        counts = counts[counts.n >= 2].sort_values(["movieId", "n"], ascending=[True, False])
        top = counts.groupby("movieId")["tag"].apply(lambda s: list(s[:15]))
        movies["tags"] = movies.movieId.map(top)
    movies["tags"] = movies.get("tags", pd.Series(index=movies.index, dtype=object))
    movies["tags"] = movies["tags"].map(lambda x: x if isinstance(x, list) else [])
    movies = movies.rename(columns={"movieId": "movie_id", "tmdbId": "tmdb_id", "imdbId": "imdb_id"})
    ratings = ratings.rename(columns={"userId": "user_id", "movieId": "movie_id"})
    return movies.reset_index(drop=True), ratings
