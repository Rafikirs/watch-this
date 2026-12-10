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


def build(cat: pd.DataFrame, min_df: int = 2) -> tuple[sp.csr_matrix, list[str]]:
    rows, ents, vals = [], [], []
    for i, r in enumerate(cat.itertuples(index=False)):
        items: dict[str, float] = {}
        for d in r.directors:
            items[f"d:{d}"] = KIND_WEIGHT["d"]
        for w in r.writers:
            items.setdefault(f"w:{w}", KIND_WEIGHT["w"])
        for j, a in enumerate(r.cast[:6]):
            items.setdefault(f"a:{a}", KIND_WEIGHT["a"] / (1 + 0.3 * j))
        for k in r.keywords:
            items.setdefault(f"k:{k.lower()}", KIND_WEIGHT["k"])
        for t in r.tags[:10]:
            items.setdefault(f"t:{t}", KIND_WEIGHT["t"])
        if r.collection:
            items[f"c:{r.collection}"] = KIND_WEIGHT["c"]
        for e, v in items.items():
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
    return M, list(ent_names[keep])


class Graph:
    def __init__(self, M: sp.csr_matrix):
        self.M = M
        # transitions film -> entité et entité -> film (lignes normalisées)
        self.F2E = _row_norm(M)
        self.E2F = _row_norm(M.T.tocsr())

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
