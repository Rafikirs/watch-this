"""Source C : voisins dans un graphe films ↔ entités.

Entités : réalisateur·rices, scénaristes, acteurs (les premiers rôles pèsent
plus), mots-clés TMDB, tags MovieLens, collection. On lance une marche aléatoire
avec retour aux graines (PageRank personnalisé) depuis les films saisis : un
film atteint par plusieurs chemins remonte. Les entités rares pèsent plus (IDF).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

KIND_WEIGHT = {"d": 3.0, "w": 1.5, "a": 1.0, "k": 0.7, "t": 0.7, "c": 3.0}


def entity_weights(directors, writers, cast, keywords, tags, collection) -> dict[str, float]:
    """Entités d'un film et leur poids brut (avant IDF)."""
    items: dict[str, float] = {}
    for d in directors:
        items[f"d:{d}"] = KIND_WEIGHT["d"]
    for w in writers:
        items.setdefault(f"w:{w}", KIND_WEIGHT["w"])
    for j, a in enumerate(list(cast)[:6]):
        items.setdefault(f"a:{a}", KIND_WEIGHT["a"] / (1 + 0.3 * j))
    for k in keywords:
        items.setdefault(f"k:{k.lower()}", KIND_WEIGHT["k"])
    for t in list(tags)[:10]:
        items.setdefault(f"t:{t}", KIND_WEIGHT["t"])
    if collection:
        items[f"c:{collection}"] = KIND_WEIGHT["c"]
    return items


def build(cat: pd.DataFrame, min_df: int = 2) -> tuple[sp.csr_matrix, list[str], np.ndarray]:
    """Renvoie (matrice films × entités pondérée, noms des entités, IDF des entités)."""
    rows, ents, vals = [], [], []
    for i, r in enumerate(cat.itertuples(index=False)):
        for e, v in entity_weights(r.directors, r.writers, r.cast, r.keywords, r.tags, r.collection).items():
            rows.append(i)
            ents.append(e)
            vals.append(v)
    ent_names, ent_idx = np.unique(np.array(ents, dtype=object), return_inverse=True)
    M = sp.csr_matrix((vals, (rows, ent_idx)), shape=(len(cat), len(ent_names)), dtype=np.float32)
    df = np.asarray((M > 0).sum(axis=0)).ravel()
    keep = df >= min_df  # une entité vue une seule fois ne relie rien
    idf = np.log(len(cat) / np.maximum(df, 1)).astype(np.float32)
    M = (M @ sp.diags(idf * keep)).tocsc()[:, keep].tocsr()
    M.eliminate_zeros()
    return M, list(ent_names[keep]), idf[keep]


class Graph:
    def __init__(self, M: sp.csr_matrix, names: list[str] | None = None, idf: np.ndarray | None = None):
        self.names = {n: j for j, n in enumerate(names or [])}
        self.idf = idf if idf is not None else np.ones(M.shape[1], dtype=np.float32)
        self._set(M)

    def _set(self, M: sp.csr_matrix) -> None:
        self.M = M.tocsr()
        # transitions film -> entité et entité -> film (lignes normalisées)
        self.F2E = _row_norm(self.M)
        self.E2F = _row_norm(self.M.T.tocsr())

    def add_film(self, items: dict[str, float]) -> None:
        """Ajoute un film hors catalogue (saisi via TMDB) relié aux entités connues."""
        cols = [self.names[e] for e in items if e in self.names]
        vals = [items[e] * self.idf[self.names[e]] for e in items if e in self.names]
        row = sp.csr_matrix((np.asarray(vals, np.float32), ([0] * len(cols), cols)), shape=(1, self.M.shape[1]))
        self._set(sp.vstack([self.M, row]))

    def scores(self, seeds: list[int], weights: list[float] | None = None,
               restart: float = 0.3, iters: int = 12) -> np.ndarray | None:
        if not seeds:
            return None
        n = self.M.shape[0]
        r = np.zeros(n, dtype=np.float32)
        w = np.ones(len(seeds)) if weights is None else np.asarray(weights)
        r[seeds] = w / w.sum()
        x = r.copy()
        for _ in range(iters):
            x = restart * r + (1 - restart) * (self.E2F.T @ (self.F2E.T @ x))
        x = x.astype(np.float32)
        x[seeds] = 0.0
        return x


def _row_norm(m: sp.csr_matrix) -> sp.csr_matrix:
    s = np.asarray(m.sum(axis=1)).ravel()
    return (sp.diags(1.0 / np.maximum(s, 1e-12)) @ m).tocsr().astype(np.float32)
