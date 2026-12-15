"""Assemblage : contraintes -> sources A/B/C -> fusion RRF -> classement LightGBM."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .query import Constraints, parse
from .sources import semantic
from .sources.collaborative import Collaborative
from .sources.graph import Graph
from .sources.keywords import Keywords

K_PER_SOURCE = 150      # candidats retenus par source
K_POPULAR = 40          # filet de sécurité : films bien notés qui passent les filtres…
P_SCOPE = 2 * K_PER_SOURCE  # … pris parmi les films déjà proches de la demande (rang < P_SCOPE dans A, B ou C)
N_CANDIDATES = 300      # après fusion
RRF_K = 60
SOURCES = ("A", "B", "C", "K")
ERA_WEIGHT = 3.0        # pénalité d'époque par rapport aux films saisis (voir _seed_profile)
ERA_FREE_YEARS = 10
ERA_FULL_YEARS = 20
GENRE_WEIGHT = 1.5      # pénalité pour un film sans genre commun avec les films saisis
MIN_HINTED = 50         # films minimum dans les genres évoqués pour s'y restreindre
KNOWN_QUANTILE = 0.90   # « connu » = parmi les 10 % de films les plus notés du catalogue
MIN_DISCOVERIES = 0.3   # au moins 30 % de films peu connus dans les résultats…
MIN_KNOWN = 0.5         # … et au moins 50 % de films connus, s'il y a de quoi

FEATURES = [
    "a_score", "a_rank", "b_score", "b_z", "b_rank", "c_score", "c_rank", "k_score", "k_rank",
    "rrf", "n_sources", "desc_sim", "seed_sim_max", "seed_sim_mean",
    "genre_match", "avoid_match", "seed_genre_jacc", "same_director", "shared_cast",
    "same_collection", "log_n_ratings", "bayes_rating", "year", "runtime",
    "n_seeds", "has_desc", "seed_year_gap",
]


@dataclass
class Candidates:
    idx: np.ndarray            # indices catalogue des candidats
    X: pd.DataFrame            # variables pour le classeur
    in_source: dict[str, np.ndarray]  # appartenance au top de chaque source (bool par candidat)


def _ranks(scores: np.ndarray | None, mask: np.ndarray) -> np.ndarray | None:
    """Rang (0 = meilleur) parmi les films autorisés ; inf ailleurs."""
    if scores is None:
        return None
    s = np.where(mask, scores, -np.inf)
    order = np.argsort(-s, kind="stable")
    r = np.empty(len(s), dtype=np.float64)
    r[order] = np.arange(len(s))
    r[~mask | ~np.isfinite(s)] = np.inf
    return r


class Recommender:
    def __init__(self, cat: pd.DataFrame, emb: np.ndarray, embedder, collab: Collaborative | None,
                 graph: Graph | None, ranker=None, keywords: Keywords | None = None, reranker=None):
        self.cat = cat.reset_index(drop=True)
        self.emb = emb
        self.embedder = embedder
        self.collab = collab
        self.graph = graph
        self.keywords = keywords
        self.reranker = reranker
        self.ranker = ranker
        self.ranker_name = ("rrf" if ranker is None else "lightgbm" if hasattr(ranker, "feature_importance")
                            else "numpy" if type(ranker).__name__ == "LinearRanker" else "sklearn")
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
        self._genres = [set(g) for g in self.cat.genres]
        self._directors = [set(d) for d in self.cat.directors]
        self._cast = [set(c[:6]) for c in self.cat.cast]
        self._coll = self.cat.collection.to_numpy(dtype=object)
        self._log_n = np.log1p(self.cat.n_ratings.to_numpy(dtype=float))
        self._bayes = self.cat.bayes_rating.to_numpy(dtype=float)
        self._year = self.cat.year.to_numpy(dtype=float)
        self._runtime = self.cat.runtime.to_numpy(dtype=float)
        self._quality = self._bayes + 0.15 * self._log_n
        n_r = self.cat.n_ratings.to_numpy(dtype=float)
        ref = n_r[~self._seed_only]
        self.known_threshold = float(np.quantile(ref, KNOWN_QUANTILE)) if len(ref) else np.inf
        self.known = n_r >= self.known_threshold

    def add_seed_from_tmdb(self, tmdb_id: int) -> int | None:
        """Index d'un film saisi via TMDB ; l'ajoute au catalogue en mémoire s'il n'y est pas.

        Il sert de graine pour A (embedding de son synopsis) et C (ses liens dans le
        graphe), pas pour B : l'ALS ne connaît que les films notés sur MovieLens.
        """
        if tmdb_id in self.tmdb_to_idx:
            return self.tmdb_to_idx[tmdb_id]
        from .data import tmdb
        from .embed import movie_text
        from .sources.graph import entity_weights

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
            if self.keywords is not None:
                self.keywords.add_unknown()
            if self.graph is not None:
                self.graph.add_film(entity_weights(row["directors"], row["writers"], row["cast"],
                                                   row["keywords"], [], row["collection"]))
            self._index()
        return self.tmdb_to_idx[tmdb_id]

    # ------------------------------------------------------------------ chargement
    @classmethod
    def load(cls) -> "Recommender":
        from .embed import load_embedder

        cat = pd.read_pickle(config.CATALOG_PATH)
        emb = np.load(config.EMB_PATH)
        collab = Collaborative(np.load(config.ALS_PATH)["item_factors"]) if config.ALS_PATH.exists() else None
        graph = None
        if config.GRAPH_PATH.exists():
            meta = pd.read_pickle(config.GRAPH_META) if config.GRAPH_META.exists() else None
            if isinstance(meta, pd.DataFrame):
                graph = Graph(sp.load_npz(config.GRAPH_PATH), list(meta.name), meta.idf.to_numpy())
            else:  # ancien format (noms seuls)
                graph = Graph(sp.load_npz(config.GRAPH_PATH), list(meta) if meta is not None else None)
        embedder = load_embedder()
        kw = Keywords.load(config.KEYWORDS_PATH, embedder) if config.KEYWORDS_PATH.exists() else None
        from . import rerank

        return cls(cat, emb, embedder, collab, graph, _load_ranker(), kw, rerank.load())

    # ------------------------------------------------------------------ candidats
    def candidates(self, c: Constraints, seeds: list[int], q_text_vec: np.ndarray | None,
                   seed_weights: list[float] | None = None, use_collab: bool = True,
                   hide_b: np.ndarray | None = None) -> Candidates:
        n = len(self.cat)
        mask = c.mask(self.cat) & ~self._seed_only
        mask[seeds] = False
        if c.hints and not c.include:
            # « flippant », « drôle », « émouvant »… : on reste dans les genres évoqués
            # tant qu'il y a de quoi choisir (sinon Babe sortait pour « maison hantée »).
            hinted = mask & np.array([bool(g & c.hints) for g in self._genres])
            if hinted.sum() >= MIN_HINTED:
                mask = hinted
        elif seeds and not c.include:
            # Films saisis seuls : au moins un genre en commun avec eux (une comédie
            # romantique ne doit pas ramener The Conjuring par un acteur partagé).
            sg = set().union(*(self._genres[i] for i in seeds))
            shared = mask & np.array([bool(g & sg) for g in self._genres])
            if sg and shared.sum() >= MIN_HINTED:
                mask = shared
        if seed_weights is None:
            if q_text_vec is not None and seeds:
                # les films saisis les plus proches de la demande pèsent davantage
                seed_weights = list(1.0 + np.clip(self.emb[seeds] @ q_text_vec, 0, 1))
            else:
                seed_weights = [1.0] * len(seeds)

        qv = semantic.query_vector(self.emb, q_text_vec, seeds)
        sa = semantic.scores(self.emb, qv)
        sb = self.collab.scores(self.collab.user_vector(seeds, seed_weights)) if self.collab and seeds and use_collab else None
        if sb is not None and hide_b is not None:  # simulation : films inconnus de l'ALS
            sb = np.where(hide_b, -np.inf, sb)
        sc = self.graph.scores(seeds, seed_weights) if self.graph is not None and seeds else None
        if sc is not None and not np.any(sc[mask] > 0):
            sc = None
        sk = self.keywords.scores(c.semantic_text) if self.keywords is not None and c.semantic_text else None
        if sk is not None and not np.any(sk[mask] > 0):
            sk = None
        sp_ = self._quality

        ranks = {"A": _ranks(sa, mask), "B": _ranks(sb, mask), "C": _ranks(sc, mask), "K": _ranks(sk, mask)}
        if sc is not None:  # un film non atteint par le graphe n'en est pas candidat
            ranks["C"][~(sc > 0)] = np.inf
        if sk is not None:  # idem pour un film sans aucun mot-clé reconnu
            ranks["K"][~(sk > 0)] = np.inf
        # Filet « films bien notés » : seulement parmi les films déjà un peu pertinents.
        # Sans cette borne, les classiques les plus notés (Pulp Fiction, Le Parrain…)
        # entraient dans chaque liste, quel que soit le film saisi, et le classeur,
        # très sensible à la popularité, les mettait en tête.
        # Avec des films saisis, aucun filet : chaque candidat doit venir d'une source.
        # Sinon, un film seul sans ALS (film récent) ramenait Là-haut ou Rain Man.
        near = np.zeros(n, dtype=bool)
        for r in ranks.values():
            if r is not None:
                near |= r < P_SCOPE
        if seeds:
            ranks["P"] = None
        else:
            ranks["P"] = _ranks(sp_, mask & near) if near.any() else _ranks(sp_, mask)
        limits = {"A": K_PER_SOURCE, "B": K_PER_SOURCE, "C": K_PER_SOURCE, "K": K_PER_SOURCE, "P": K_POPULAR}
        weights = {"A": 1.0, "B": 1.0, "C": 1.0, "K": 1.0, "P": 0.3}
        rrf = np.zeros(n)
        pool = np.zeros(n, dtype=bool)
        for k, r in ranks.items():
            if r is None:
                continue
            top = r < limits[k]
            pool |= top
            rrf += np.where(np.isfinite(r), weights[k] / (RRF_K + r), 0.0)
        idx = np.flatnonzero(pool)
        idx = idx[np.argsort(-rrf[idx], kind="stable")][:N_CANDIDATES]

        in_source = {k: (ranks[k][idx] < limits[k]) if ranks[k] is not None else np.zeros(len(idx), bool)
                     for k in SOURCES}
        X = self._features(idx, c, seeds, q_text_vec, sa, sb, sc, sk, ranks, rrf, in_source)
        return Candidates(idx, X, in_source)

    def _features(self, idx, c, seeds, q_text_vec, sa, sb, sc, sk, ranks, rrf, in_source) -> pd.DataFrame:
        nan = np.full(len(idx), np.nan)
        f: dict[str, np.ndarray] = {}
        f["a_score"] = sa[idx] if sa is not None else nan
        f["a_rank"] = np.log1p(ranks["A"][idx]) if ranks["A"] is not None else nan
        if sb is not None:
            valid = np.isfinite(sb)
            mu, sd = sb[valid].mean(), sb[valid].std() + 1e-8
            f["b_score"] = np.where(np.isfinite(sb[idx]), sb[idx], np.nan)
            f["b_z"] = (f["b_score"] - mu) / sd
            f["b_rank"] = np.log1p(ranks["B"][idx])
        else:
            f["b_score"] = f["b_z"] = f["b_rank"] = nan
        if sc is not None:
            f["c_score"] = sc[idx] / max(sc.max(), 1e-12)
            f["c_rank"] = np.log1p(ranks["C"][idx])
        else:
            f["c_score"] = f["c_rank"] = nan
        if sk is not None:
            f["k_score"] = sk[idx] / max(sk.max(), 1e-12)
            f["k_rank"] = np.log1p(ranks["K"][idx])
        else:
            f["k_score"] = f["k_rank"] = nan
        for k in ("a_rank", "b_rank", "c_rank", "k_rank"):
            f[k] = np.where(np.isfinite(f[k]), f[k], 12.0)
        f["rrf"] = rrf[idx]
        f["n_sources"] = sum(v.astype(float) for v in in_source.values())
        f["desc_sim"] = self.emb[idx] @ q_text_vec if q_text_vec is not None else nan
        if seeds:
            sims = self.emb[idx] @ self.emb[seeds].T
            f["seed_sim_max"], f["seed_sim_mean"] = sims.max(1), sims.mean(1)
            sg = [self._genres[s] for s in seeds]
            sd_ = set().union(*(self._directors[s] for s in seeds))
            scast = set().union(*(self._cast[s] for s in seeds))
            scoll = {self._coll[s] for s in seeds} - {""}
            f["seed_genre_jacc"] = np.array([
                np.mean([len(self._genres[i] & g) / max(len(self._genres[i] | g), 1) for g in sg]) for i in idx])
            f["same_director"] = np.array([float(bool(self._directors[i] & sd_)) for i in idx])
            f["shared_cast"] = np.array([float(len(self._cast[i] & scast)) for i in idx])
            f["same_collection"] = np.array([float(self._coll[i] in scoll) for i in idx])
            # écart d'époque avec les films saisis : qui saisit un film de 2026 veut rarement du 1957
            sy = self._year[seeds]
            sy = sy[np.isfinite(sy)]
            f["seed_year_gap"] = np.abs(self._year[idx] - np.median(sy)) if len(sy) else nan
        else:
            for k in ("seed_sim_max", "seed_sim_mean", "seed_genre_jacc", "same_director", "shared_cast", "same_collection",
                      "seed_year_gap"):
                f[k] = nan
        wanted, avoid = c.wanted_genres, c.avoid_hints
        f["genre_match"] = (np.array([len(self._genres[i] & wanted) / len(wanted) for i in idx]) if wanted else nan)
        f["avoid_match"] = np.array([float(len(self._genres[i] & avoid)) for i in idx])
        f["log_n_ratings"] = self._log_n[idx]
        f["bayes_rating"] = self._bayes[idx]
        f["year"] = self._year[idx]
        f["runtime"] = self._runtime[idx]
        f["n_seeds"] = np.full(len(idx), float(len(seeds)))
        f["has_desc"] = np.full(len(idx), float(q_text_vec is not None))
        return pd.DataFrame(f)[FEATURES]

    # ------------------------------------------------------------------ API haut niveau
    def score(self, cand: Candidates) -> np.ndarray:
        if self.ranker is not None and len(cand.idx):
            return np.asarray(self.ranker.predict(cand.X.to_numpy(dtype=np.float64)))
        return cand.X["rrf"].to_numpy()

    def encode_query(self, c: Constraints) -> np.ndarray | None:
        if not c.semantic_text:
            return None
        return self.embedder.encode([c.semantic_text])[0]

    def recommend(self, description: str, seed_ids: list[int], n: int = 20,
                  tmdb_ids: list[int] | None = None) -> dict:
        c = parse(description)
        seeds = [self.id_to_idx[s] for s in dict.fromkeys(seed_ids) if s in self.id_to_idx]
        for t in dict.fromkeys(tmdb_ids or []):
            i = self.add_seed_from_tmdb(int(t))
            if i is not None and i not in seeds:
                seeds.append(i)
        q = self.encode_query(c)
        cand = self.candidates(c, seeds, q)
        s = self.score(cand)
        if seeds and c.year_min is None and c.year_max is None:
            s = self._seed_profile(s, cand)
        if self.reranker is not None and description.strip() and len(cand.idx) > 1:
            s = self._rerank(description.strip(), cand, s)
        ranked = np.argsort(-s, kind="stable")
        order = mix_known(ranked, self.known[cand.idx[ranked]], n)
        results = []
        for j in order:
            i = int(cand.idx[j])
            results.append({
                **self.movie_card(i),
                "score": float(s[j]),
                "sources": [k for k in SOURCES if cand.in_source[k][j]],
                "discovery": not bool(self.known[i]),
            })
        return {
            "filters": c.describe(),
            "intent": c.semantic_text,
            "n_candidates": int(len(cand.idx)),
            "ranker": self.ranker_name,
            "reranker": getattr(self.reranker, "model_name", None),
            "results": results,
        }

    def _seed_profile(self, s: np.ndarray, cand: Candidates) -> np.ndarray:
        """Rapproche les résultats de l'époque et des genres des films saisis.

        Le classeur apprend sur MovieLens, dont les notes s'arrêtent en 2023 : il n'a
        jamais vu de film saisi récent et proposait des films des années 1930 à 1990
        pour une comédie romantique de 2026. On retire donc au score (centré-réduit)
        jusqu'à ERA_WEIGHT pour un écart d'époque de plus de 10 ans (pénalité pleine
        à 30 ans), et jusqu'à GENRE_WEIGHT pour un film sans genre commun.
        """
        z = (s - s.mean()) / (s.std() + 1e-9)
        gap = cand.X["seed_year_gap"].to_numpy(dtype=float)
        era = np.clip((np.nan_to_num(gap, nan=0.0) - ERA_FREE_YEARS) / ERA_FULL_YEARS, 0, 1)
        jacc = np.nan_to_num(cand.X["seed_genre_jacc"].to_numpy(dtype=float), nan=1.0)
        return z - ERA_WEIGHT * era - GENRE_WEIGHT * (1 - jacc)

    def _rerank(self, description: str, cand: Candidates, s: np.ndarray) -> np.ndarray:
        from . import rerank
        from .text import GENRE_LABELS

        top = np.argsort(-s, kind="stable")[: rerank.N_RERANK]
        docs = [rerank.doc_text(self.cat.iloc[int(cand.idx[j])], GENRE_LABELS) for j in top]
        try:
            cross = self.reranker.scores(description, docs)
        except Exception as e:
            print(f"⚠ Reclasseur en échec ({type(e).__name__}) : ordre du classeur conservé.")
            return s
        return rerank.rerank(s, cross, top)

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

    `ranked` est l'ordre du classeur, `known` dit pour chaque position si le film
    est « connu ». On suit l'ordre du classeur, sauf quand l'une des deux
    familles prend du retard sur sa part minimale : on prend alors le meilleur
    film de cette famille. Les découvertes ne sont cherchées que parmi les
    3 × n premiers (au moins 50) pour ne pas remonter un film peu pertinent.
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
        if pick is None:  # ordre du classeur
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


def _load_ranker():
    """LightGBM si possible, sinon le repli scikit-learn, sinon rien (ordre RRF)."""
    if config.RANKER_PATH.exists():
        try:
            import lightgbm as lgb

            return lgb.Booster(model_file=str(config.RANKER_PATH))
        except Exception as e:
            print(f"⚠ LightGBM ne se charge pas ({type(e).__name__}) : relance `python -m watchthis.build ranker`.")
    if config.RANKER_FALLBACK_PATH.exists():
        import pickle

        with open(config.RANKER_FALLBACK_PATH, "rb") as f:
            return pickle.load(f)
    return None


def load_metrics() -> dict:
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return {}
