"""TV show recommendations from liked shows.

Same principle as for movies (see watchthis/recommender.py), with:
  - style: estimated vectors in the Tag Genome space (series/style.py);
  - the "collaborative" part: the graph of related shows from Trakt + TMDB (series/links.py).
For each liked show: style filter (STYLE_POOL closest, cosine ≥ MIN_STYLE), then
score = W_LINKS × graph rank + W_STYLE × style rank + W_QUALITY × mean rating rank
+ W_PEOPLE × same creators / actors − era penalty. Several shows: they take turns,
with a bonus for shows kept by several seeds.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from ..recommender import _pct, mix_known
from ..sources.style import Style
from . import paths
from .links import Links, load as load_links
from ..text import english_genres

STYLE_POOL = 150
MIN_STYLE = 0.15
W_LINKS = 0.45
W_STYLE = 0.40
W_QUALITY = 0.10
W_PEOPLE = 0.05
ERA_WEIGHT = 0.20
ERA_FREE_YEARS = 10
ERA_FULL_YEARS = 20
MULTI_BONUS = 0.15
UNLINKED = 0.2          # "collaborative" rank of a show with no link to the seed
KNOWN_QUANTILE = 0.80   # "known" = among the 20% most voted shows


class SeriesRecommender:
    def __init__(self, cat: pd.DataFrame, embedder, style: Style, links: Links):
        self.cat = cat.reset_index(drop=True)
        if "seed_only" not in self.cat:
            self.cat["seed_only"] = False
        self.embedder = embedder
        self.style = style
        self.links = links
        self._lock = threading.Lock()
        self._index()

    @classmethod
    def load(cls) -> "SeriesRecommender":
        from ..embed import load_embedder

        if not paths.STYLE_PATH.exists():
            raise FileNotFoundError("TV show data missing: run `python -m watchthis.series.build all`.")
        cat = pd.read_pickle(paths.CATALOG_PATH)
        cat["genres"] = cat.genres.map(english_genres)  # catalogs built before the English keys
        return cls(cat, load_embedder(), Style.load(paths.STYLE_PATH), load_links(paths.LINKS_PATH))

    def _index(self) -> None:
        c = self.cat
        self.tmdb_to_idx = {int(t): i for i, t in enumerate(c.tmdb_id)}
        self._seed_only = c.seed_only.to_numpy(dtype=bool)
        self._people = [set(a) | set(b[:5]) for a, b in zip(c.created_by, c.cast)]
        self._creators = [set(a) for a in c.created_by]
        self._year = c.year.to_numpy(dtype=float)
        n, avg = c.vote_count.to_numpy(dtype=float), c.vote_average.to_numpy(dtype=float)
        m, mean = 200.0, float(np.average(avg, weights=n + 1)) if len(c) else 7.0
        self._bayes = (n * avg + m * mean) / (n + m)
        ref = n[~self._seed_only]
        self.known_threshold = float(np.quantile(ref, KNOWN_QUANTILE)) if len(ref) else np.inf
        self.known = n >= self.known_threshold

    def add_seed(self, tmdb_id: int) -> int | None:
        """Show entered from outside the catalog: style estimated from its content, TMDB/Trakt links."""
        if tmdb_id in self.tmdb_to_idx:
            return self.tmdb_to_idx[tmdb_id]
        from ..embed import movie_text
        from . import tmdb_tv, trakt
        from .links import W_TMDB, W_TRAKT

        try:
            d = tmdb_tv.details(tmdb_id)
        except Exception as e:
            print(f"⚠ TMDB show {tmdb_id}: {e}")
            return None
        if not d:
            return None
        row = tmdb_tv.catalog_row(tmdb_id, d)
        row["seed_only"] = True
        vec = self.embedder.encode([movie_text(row)])[0]
        lists = [(row["recommendations"], W_TMDB)]
        if trakt.client_id():
            try:
                with trakt._client() as client:
                    lists.append((trakt.related_for(client, tmdb_id, row["imdb_id"]), W_TRAKT))
            except Exception as e:
                print(f"⚠ Trakt {tmdb_id}: {e}")
        with self._lock:
            if tmdb_id in self.tmdb_to_idx:
                return self.tmdb_to_idx[tmdb_id]
            self.cat = pd.concat([self.cat, pd.DataFrame([row])], ignore_index=True)
            self.style.add_film(vec, row["genres"], row["keywords"])
            self.links.add_unknown(lists, self.tmdb_to_idx)
            self._index()
        return self.tmdb_to_idx[tmdb_id]

    # ------------------------------------------------------------------ core
    def seed_scores(self, seed: int, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sim = self.style.similarity(seed)
        s = np.where(allowed, sim, -np.inf)
        pool = np.argsort(-s)[:STYLE_POOL]
        pool = pool[s[pool] >= MIN_STYLE]
        if not len(pool):
            return pool, np.zeros(0)
        lk = self.links.scores(seed)[pool]
        linked = lk > 0
        lp = np.full(len(pool), UNLINKED)
        if linked.any():
            lp[linked] = UNLINKED + (1 - UNLINKED) * _pct(lk[linked])
        people = np.array([0.6 * bool(self._creators[i] & self._creators[seed])
                           + 0.4 * min(len(self._people[i] & self._people[seed]), 2) / 2 for i in pool])
        score = W_LINKS * lp + W_STYLE * _pct(sim[pool]) + W_QUALITY * _pct(self._bayes[pool]) + W_PEOPLE * people
        if np.isfinite(self._year[seed]):
            gap = np.abs(np.nan_to_num(self._year[pool], nan=self._year[seed]) - self._year[seed])
            score -= ERA_WEIGHT * np.clip((gap - ERA_FREE_YEARS) / ERA_FULL_YEARS, 0, 1)
        return pool, score

    def rank(self, seeds: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.cat)
        allowed = ~self._seed_only
        allowed[seeds] = False
        P = np.full((len(seeds), n), -np.inf)
        for k, s in enumerate(seeds):
            pool, score = self.seed_scores(s, allowed)
            P[k, pool] = score
        idx = np.flatnonzero(np.isfinite(P).any(0))
        if not len(idx):
            return idx, np.zeros(0), np.zeros(0, dtype=int)
        P = P[:, idx]
        best_k = np.argmax(P, axis=0)
        best = P[best_k, np.arange(len(idx))]
        if len(seeds) > 1:
            best = best + MULTI_BONUS * (np.where(np.isfinite(P), P, 0.0).sum(0) - best) / (len(seeds) - 1)
        queues = [list(idx[best_k == k][np.argsort(-best[best_k == k], kind="stable")]) for k in range(len(seeds))]
        score_of = dict(zip(idx.tolist(), best.tolist()))
        seed_of = dict(zip(idx.tolist(), [seeds[k] for k in best_k]))
        order: list[int] = []
        while any(queues):
            order += sorted((int(q[0]) for q in queues if q), key=lambda i: -score_of[i])
            queues = [q[1:] for q in queues]
        return (np.array(order, dtype=int), np.array([score_of[i] for i in order]),
                np.array([seed_of[i] for i in order], dtype=int))

    def recommend(self, tmdb_ids: list[int], n: int = 24) -> dict:
        seeds = []
        for t in dict.fromkeys(tmdb_ids):
            i = self.add_seed(int(t))
            if i is not None and i not in seeds:
                seeds.append(i)
        if not seeds:
            return {"n_candidates": 0, "results": []}
        idx, score, seed_of = self.rank(seeds)
        order = mix_known(np.arange(len(idx)), self.known[idx], n)
        out = []
        for j in order:
            i, s = int(idx[j]), int(seed_of[j])
            out.append({**self.card(i), "score": float(score[j]),
                        "because": self.cat.title[s],
                        "shared": self.style.shared_tags(i, s),
                        "discovery": not bool(self.known[i])})
        return {"n_candidates": int(len(idx)), "results": out}

    def card(self, i: int) -> dict:
        r = self.cat.iloc[i]
        return {
            "tmdb_id": int(r.tmdb_id), "title": r.title,
            "original_title": r.original_title if r.original_title != r.title else "",
            "year": None if pd.isna(r.year) else int(r.year),
            "year_end": None if pd.isna(r.year_end) else int(r.year_end),
            "status": r.status, "n_seasons": int(r.n_seasons), "genres": list(r.genres),
            "creators": list(r.created_by[:2]), "networks": list(r.networks[:2]),
            "overview": (r.overview or r.overview_fr or "")[:400],
            "poster": f"https://image.tmdb.org/t/p/w342{r.poster_path}" if r.poster_path else None,
        }
