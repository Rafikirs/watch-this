"""Recommandations à partir des films aimés : filtre de style, puis classement collaboratif.

Pour chaque film aimé (une « graine ») :
  1. Filtre de style : on ne garde que les films dont le vecteur de style (Tag
     Genome) est proche de celui de la graine : les STYLE_POOL plus proches, avec
     un cosinus d'au moins MIN_STYLE. Un film qui ne ressemble à aucune graine ne
     peut pas être proposé, aussi populaire soit-il.
  2. Classement des films retenus, par une note entre 0 et 1 :
       W_COLLAB  × rang collaboratif (ALS : les gens qui ont aimé la graine ont aimé ce film)
     + W_STYLE   × rang de ressemblance de style
     + W_QUALITY × rang de note moyenne (évite les navets bien placés)
     + W_PEOPLE  × même réalisateur, scénariste ou acteurs (petit bonus)
     − ERA_WEIGHT × écart d'époque (au-delà de ERA_FREE_YEARS)
     Les « rangs » sont des percentiles parmi les films retenus pour cette graine.
  3. Plusieurs graines : un film garde la note de la graine qui lui va le mieux,
     plus un bonus s'il est aussi retenu par d'autres graines. On alterne ensuite
     les graines pour que chacune soit représentée.
  4. Dosage connus / découvertes (mix_known).

Une graine sans notes MovieLens (film récent) n'a pas de voisins collaboratifs :
on prend comme « graines relais » ses RELAYS plus proches voisins de style qui, eux,
ont des notes.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from . import config
from .sources.collaborative import Collaborative
from .sources.style import Style

STYLE_POOL = 200        # films retenus par graine (les plus proches en style)…
MIN_STYLE = 0.15        # … avec au moins ce cosinus de style
W_COLLAB = 0.45
W_STYLE = 0.40
W_QUALITY = 0.10
W_PEOPLE = 0.05
ERA_WEIGHT = 0.25       # pénalité maximale d'époque (sur une note entre 0 et 1)
ERA_FREE_YEARS = 10
ERA_FULL_YEARS = 20
MULTI_BONUS = 0.15      # bonus pour un film retenu par plusieurs graines
RELAYS = 5              # graines relais pour un film saisi sans notes MovieLens
UNKNOWN_COLLAB = 0.35   # rang collaboratif donné à un film sans notes MovieLens
KNOWN_QUANTILE = 0.90   # « connu » = parmi les 10 % de films les plus notés du catalogue
MIN_DISCOVERIES = 0.3   # au moins 30 % de films peu connus dans les résultats…
MIN_KNOWN = 0.5         # … et au moins 50 % de films connus, s'il y a de quoi


def _pct(x: np.ndarray) -> np.ndarray:
    """Percentile (0 = pire, 1 = meilleur) de chaque valeur dans x."""
    if len(x) <= 1:
        return np.ones(len(x))
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r / (len(x) - 1)


class Recommender:
    def __init__(self, cat: pd.DataFrame, emb: np.ndarray, embedder, collab: Collaborative | None,
                 style: Style):
        self.cat = cat.reset_index(drop=True)
        self.emb = emb
        self.embedder = embedder
        self.collab = collab
        self.style = style
        if "source" not in self.cat:
            self.cat["source"] = "movielens"
        self._index()
        self.enriched = bool(self.cat.get("enriched", pd.Series([False])).any())
        self._lock = threading.Lock()

    def _index(self) -> None:
        self.id_to_idx = {int(m): i for i, m in enumerate(self.cat.movie_id)}
        self.tmdb_to_idx = {int(t): i for i, t in enumerate(self.cat.tmdb_id) if pd.notna(t)}
        # films ajoutés à la volée (saisis via TMDB) : graines possibles, jamais recommandés
        self._seed_only = (self.cat.source == "seed").to_numpy()
        self._directors = [set(d) for d in self.cat.directors]
        self._writers = [set(w) for w in self.cat.writers]
        self._cast = [set(c[:6]) for c in self.cat.cast]
        self._year = self.cat.year.to_numpy(dtype=float)
        self._bayes = np.nan_to_num(self.cat.bayes_rating.to_numpy(dtype=float), nan=3.0)
        n_r = self.cat.n_ratings.to_numpy(dtype=float)
        ref = n_r[~self._seed_only]
        self.known_threshold = float(np.quantile(ref, KNOWN_QUANTILE)) if len(ref) else np.inf
        self.known = n_r >= self.known_threshold
        self._has_collab = (self.collab.known if self.collab is not None
                            else np.zeros(len(self.cat), dtype=bool))

    def add_seed_from_tmdb(self, tmdb_id: int) -> int | None:
        """Index d'un film saisi via TMDB ; l'ajoute au catalogue en mémoire s'il n'y est pas.

        Son vecteur de style est estimé à partir de son synopsis, ses genres et ses
        mots-clés ; il n'a pas de notes MovieLens (graines relais pour le collaboratif).
        """
        if tmdb_id in self.tmdb_to_idx:
            return self.tmdb_to_idx[tmdb_id]
        from .data import tmdb
        from .embed import movie_text

        try:
            d = tmdb.details(tmdb_id)
        except Exception as e:
            print(f"⚠ TMDB {tmdb_id} : {e}")
            return None
        if not d:
            return None
        row = tmdb.catalog_row(tmdb_id, d)
        row.update(source="seed", n_ratings=0, mean_rating=float("nan"), bayes_rating=float("nan"))
        vec = self.embedder.encode([movie_text(row)])
        with self._lock:
            if tmdb_id in self.tmdb_to_idx:
                return self.tmdb_to_idx[tmdb_id]
            self.cat = pd.concat([self.cat, pd.DataFrame([row])], ignore_index=True)
            self.emb = np.vstack([self.emb, vec.astype(self.emb.dtype)])
            if self.collab is not None:
                self.collab.add_unknown()
            self.style.add_film(vec[0], row["genres"], row["keywords"])
            self._index()
        return self.tmdb_to_idx[tmdb_id]

    # ------------------------------------------------------------------ chargement
    @classmethod
    def load(cls) -> "Recommender":
        from .embed import load_embedder

        if not config.STYLE_PATH.exists():
            raise FileNotFoundError("Vecteurs de style absents : lance `python -m watchthis.build style`.")
        cat = pd.read_pickle(config.CATALOG_PATH)
        emb = np.load(config.EMB_PATH)
        collab = Collaborative(np.load(config.ALS_PATH)["item_factors"]) if config.ALS_PATH.exists() else None
        return cls(cat, emb, load_embedder(), collab, Style.load(config.STYLE_PATH))

    # ------------------------------------------------------------------ cœur
    def collab_scores(self, seed: int, style_sim: np.ndarray | None = None) -> np.ndarray | None:
        """Scores collaboratifs pour une graine (ou ses graines relais si elle n'a pas de notes)."""
        if self.collab is None:
            return None
        if self._has_collab[seed]:
            seeds, w = [seed], [1.0]
        else:
            if style_sim is None:
                style_sim = self.style.similarity(seed)
            s = np.where(self._has_collab & ~self._seed_only, style_sim, -np.inf)
            s[seed] = -np.inf
            seeds = list(np.argsort(-s)[:RELAYS])
            w = list(np.clip(s[seeds], 0.05, None))
        return self.collab.scores(self.collab.user_vector(seeds, w))

    def _people(self, seed: int, idx: np.ndarray) -> np.ndarray:
        d, wr, c = self._directors[seed], self._writers[seed], self._cast[seed]
        return np.array([0.5 * bool(self._directors[i] & d) + 0.3 * bool(self._writers[i] & wr)
                         + 0.2 * min(len(self._cast[i] & c), 2) / 2 for i in idx])

    def seed_scores(self, seed: int, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(films retenus, leur note, leur similarité de style) pour une graine."""
        sim = self.style.similarity(seed)
        s = np.where(allowed, sim, -np.inf)
        pool = np.argsort(-s)[:STYLE_POOL]
        pool = pool[s[pool] >= MIN_STYLE]
        if not len(pool):
            return pool, np.zeros(0), np.zeros(0)
        sb = self.collab_scores(seed, sim)
        if sb is not None:
            cp = _pct(sb[pool])
            cp = np.where(self._has_collab[pool], cp, UNKNOWN_COLLAB)
        else:
            cp = np.full(len(pool), UNKNOWN_COLLAB)
        score = (W_COLLAB * cp + W_STYLE * _pct(sim[pool]) + W_QUALITY * _pct(self._bayes[pool])
                 + W_PEOPLE * self._people(seed, pool))
        if np.isfinite(self._year[seed]):
            gap = np.abs(np.nan_to_num(self._year[pool], nan=self._year[seed]) - self._year[seed])
            score -= ERA_WEIGHT * np.clip((gap - ERA_FREE_YEARS) / ERA_FULL_YEARS, 0, 1)
        return pool, score, sim[pool]

    def rank(self, seeds: list[int], exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Films classés (indices), leur note, et la graine qui les a amenés."""
        n = len(self.cat)
        allowed = ~self._seed_only
        allowed[seeds] = False
        if exclude is not None:
            allowed &= ~exclude
        per_seed = np.full((len(seeds), n), -np.inf)
        for k, s in enumerate(seeds):
            pool, score, _ = self.seed_scores(s, allowed)
            per_seed[k, pool] = score
        reached = np.isfinite(per_seed).any(0)
        idx = np.flatnonzero(reached)
        if not len(idx):
            return idx, np.zeros(0), np.zeros(0, dtype=int)
        P = per_seed[:, idx]
        best_k = np.argmax(P, axis=0)
        best = P[best_k, np.arange(len(idx))]
        if len(seeds) > 1:
            others = np.where(np.isfinite(P), P, 0.0).sum(0) - best
            best = best + MULTI_BONUS * others / (len(seeds) - 1)
        # alterner les graines : chaque graine propose à tour de rôle son meilleur film
        queues = [list(idx[best_k == k][np.argsort(-best[best_k == k], kind="stable")]) for k in range(len(seeds))]
        score_of = dict(zip(idx.tolist(), best.tolist()))
        seed_of = dict(zip(idx.tolist(), [seeds[k] for k in best_k]))
        order: list[int] = []
        while any(queues):
            heads = sorted((q[0] for q in queues if q), key=lambda i: -score_of[i])
            for i in heads:
                order.append(int(i))
            queues = [q[1:] for q in queues]
        order_a = np.array(order, dtype=int)
        return (order_a, np.array([score_of[i] for i in order]),
                np.array([seed_of[i] for i in order], dtype=int))

    # ------------------------------------------------------------------ API haut niveau
    def recommend(self, seed_ids: list[int], n: int = 24, tmdb_ids: list[int] | None = None) -> dict:
        seeds = [self.id_to_idx[s] for s in dict.fromkeys(seed_ids) if s in self.id_to_idx]
        for t in dict.fromkeys(tmdb_ids or []):
            i = self.add_seed_from_tmdb(int(t))
            if i is not None and i not in seeds:
                seeds.append(i)
        if not seeds:
            return {"n_candidates": 0, "results": []}
        idx, score, seed_of = self.rank(seeds)
        order = mix_known(np.arange(len(idx)), self.known[idx], n)
        results = []
        for j in order:
            i, s = int(idx[j]), int(seed_of[j])
            results.append({
                **self.movie_card(i),
                "score": float(score[j]),
                "because": self.cat.title_fr[s] or self.cat.title[s],
                "shared": self.style.shared_tags(i, s),
                "discovery": not bool(self.known[i]),
            })
        return {"n_candidates": int(len(idx)), "results": results}

    def movie_card(self, i: int) -> dict:
        r = self.cat.iloc[i]
        return {
            "movie_id": None if r.source == "seed" else int(r.movie_id),
            "title": r.title,
            "title_fr": r.title_fr or (r.alt_titles[0] if r.alt_titles else ""),
            "year": None if pd.isna(r.year) else int(r.year),
            "runtime": None if pd.isna(r.runtime) else int(r.runtime),
            "genres": list(r.genres),
            "language": r.original_language,
            "directors": list(r.directors[:2]),
            "overview": (r.overview_fr or r.overview or "")[:400],
            "poster": f"https://image.tmdb.org/t/p/w342{r.poster_path}" if r.poster_path else None,
            "tmdb_id": None if pd.isna(r.tmdb_id) else int(r.tmdb_id),
        }


def mix_known(ranked: np.ndarray, known: np.ndarray, n: int,
              min_discoveries: float | None = None, min_known: float | None = None,
              reach: int | None = None) -> np.ndarray:
    """Mélange films connus et découvertes dans les `n` premiers résultats.

    `ranked` est l'ordre de classement, `known` dit pour chaque position si le film
    est « connu ». On suit l'ordre, sauf quand l'une des deux familles prend du
    retard sur sa part minimale : on prend alors le meilleur film de cette famille.
    Tous les films classés ont passé le filtre de style.
    """
    min_discoveries = MIN_DISCOVERIES if min_discoveries is None else min_discoveries
    min_known = MIN_KNOWN if min_known is None else min_known
    ranked, known = np.asarray(ranked), np.asarray(known, dtype=bool)
    reach = len(ranked) if reach is None else reach
    pools = {True: [int(j) for j, k in zip(ranked, known) if k],
             False: [int(j) for j, k in zip(ranked[:reach], known[:reach]) if not k]}
    pos = {int(j): r for r, j in enumerate(ranked)}
    taken: set[int] = set()
    out: list[int] = []
    count = {True: 0, False: 0}

    def pop(family: bool) -> int | None:
        while pools[family] and pools[family][0] in taken:
            pools[family].pop(0)
        return pools[family].pop(0) if pools[family] else None

    while len(out) < min(n, len(ranked)):
        c = len(out) + 1
        pick = None
        if count[False] < int(c * min_discoveries):
            pick = pop(False)
            fam = False
        if pick is None and count[True] < int(c * min_known):
            pick = pop(True)
            fam = True
        if pick is None:  # ordre du classement
            heads = [(f, p) for f in (True, False) for p in [pop(f)] if p is not None]
            if not heads:
                rest = [int(j) for j in ranked if int(j) not in taken]
                if not rest:
                    break
                fam, pick = None, rest[0]
            else:
                heads.sort(key=lambda fp: pos[fp[1]])
                (fam, pick), *others = heads
                for f, p in others:  # on remet en tête de file celui qu'on n'a pas pris
                    pools[f].insert(0, p)
        taken.add(pick)
        out.append(pick)
        if fam is not None:
            count[fam] += 1
    return np.array(out, dtype=int)
