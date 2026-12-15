"""Small synthetic dataset: for the tests and to try the site without downloading
anything (`python -m watchthis.build all --synthetic`). Movies and ratings are made
up; only the structure mimics MovieLens + TMDB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THEMES = [
    ("comedy", ["comedy"], ["absurd", "zany", "road trip", "friendship", "dinner", "mix-up"], "fr"),
    ("romcom", ["comedy", "romance"], ["wedding", "meeting", "love", "paris", "date"], "en"),
    ("horror", ["horror", "thriller"], ["ghost", "haunted house", "possession", "blood", "night"], "en"),
    ("scifi", ["scifi", "drama"], ["space", "astronaut", "time", "planet", "artificial intelligence"], "en"),
    ("crime", ["crime", "thriller"], ["heist", "police", "mafia", "investigation", "revenge"], "ko"),
    ("animation", ["animation", "family"], ["magic", "spirit", "forest", "dragon", "journey"], "ja"),
    ("western", ["western"], ["desert", "sheriff", "duel", "horses", "gold"], "en"),
    ("drama", ["drama"], ["family", "grief", "war", "memory", "exile"], "fr"),
]


def make(n_movies: int = 480, n_users: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_movies):
        t = i % len(THEMES)
        name, genres, kws, lang = THEMES[t]
        k = list(rng.choice(kws, size=3, replace=False))
        director = f"Director {name.title()} {rng.integers(0, 6)}"
        cast = [f"Actor {name} {rng.integers(0, 15)}" for _ in range(4)]
        year = int(rng.integers(1950, 2025))
        runtime = int(np.clip(rng.normal(150 if t in (3, 6) else 95, 15), 70, 200))
        rows.append({
            "movie_id": i + 1,
            "title": f"{name.title()} No. {i + 1}",
            "alt_titles": [],
            "year": float(year),
            "genres": sorted(genres),
            "tmdb_id": float(10000 + i),
            "imdb_id": "",
            "tags": [],
            "overview": f"A {name} movie: {', '.join(k)}.",
            "overview_fr": "",
            "title_fr": "",
            "original_title": "",
            "original_language": lang,
            "poster_path": "",
            "collection": f"Saga {name}" if i % 40 == 0 else "",
            "runtime": float(runtime),
            "directors": [director],
            "writers": [],
            "cast": cast,
            "keywords": k,
            "enriched": True,
            "theme": t,
        })
    cat = pd.DataFrame(rows)
    quality = rng.normal(0, 0.6, n_movies)
    pop = rng.pareto(1.5, n_movies) + 1

    rats = []
    for u in range(n_users):
        favs = set(rng.choice(len(THEMES), size=2, replace=False))
        n = int(rng.integers(20, 60))
        items = rng.choice(n_movies, size=n, replace=False, p=pop / pop.sum())
        for i in items:
            base = 4.2 if cat.theme[i] in favs else 2.4
            r = np.clip(np.round((base + quality[i] + rng.normal(0, 0.5)) * 2) / 2, 0.5, 5)
            rats.append((u + 1, i + 1, r))
    ratings = pd.DataFrame(rats, columns=["user_id", "movie_id", "rating"])
    stats = ratings.groupby("movie_id").rating.agg(["count", "mean"])
    cat["n_ratings"] = cat.movie_id.map(stats["count"]).fillna(0).astype(int)
    cat["mean_rating"] = cat.movie_id.map(stats["mean"]).fillna(3.0)
    cat = cat[cat.n_ratings > 0].reset_index(drop=True)
    return cat, ratings


STYLE_TAGS = [
    ["funny", "absurd", "witty"], ["romantic", "feel-good", "cute"], ["scary", "creepy", "gore"],
    ["space", "futuristic", "cerebral"], ["violent", "heist", "noir"], ["whimsical", "magic", "colourful"],
    ["desert", "gunfight", "frontier"], ["sad", "melancholic", "slow paced"],
]


def genome(cat: pd.DataFrame, coverage: float = 0.8, seed: int = 0) -> pd.DataFrame:
    """Fake Tag Genome (tag, item_id, score): each theme has its own style tags.

    One tag is a director's name, to check that it gets removed.
    """
    rng = np.random.default_rng(seed)
    tags = [t for ts in STYLE_TAGS for t in ts] + ["good soundtrack", "twist ending", cat.directors[0][0].lower()]
    covered = cat[rng.random(len(cat)) < coverage]
    rows = []
    for r in covered.itertuples(index=False):
        mine = set(STYLE_TAGS[r.theme])
        for t in tags:
            base = 0.8 if t in mine else 0.1
            rows.append((t, int(r.movie_id), float(np.clip(base + rng.normal(0, 0.1), 0, 1))))
    return pd.DataFrame(rows, columns=["tag", "item_id", "score"])
