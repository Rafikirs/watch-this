"""« Collaboratif » des séries : graphe des séries liées.

Pas de base publique de notes de séries assez grande : on s'appuie sur les listes
de séries liées.
  - Trakt : calculées d'après ce que regardent ses utilisateurs (poids 1) ;
  - TMDB « recommendations » : d'après l'activité de ses utilisateurs (poids 0,5).
Plus une série est haut dans la liste, plus le lien compte. Le graphe est rendu à
moitié symétrique (si A mène à B, B mène un peu à A), et on ajoute les liens à
deux pas (amis d'amis) avec un poids plus faible, pour départager plus de séries.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

W_TRAKT = 1.0
W_TMDB = 0.5
RANK_DECAY = 5.0
SYMMETRY = 0.5
TWO_HOPS = 0.3


def build(n: int, index: dict[int, int], trakt_lists: list[list[int] | None],
          tmdb_lists: list[list[int]]) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i in range(n):
        for lst, w in ((trakt_lists[i] or [], W_TRAKT), (tmdb_lists[i] or [], W_TMDB)):
            for r, t in enumerate(lst):
                j = index.get(int(t))
                if j is not None and j != i:
                    rows.append(i)
                    cols.append(j)
                    vals.append(w / (1.0 + r / RANK_DECAY))
    L = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    L.sum_duplicates()
    return (L + SYMMETRY * L.T).tocsr()


class Links:
    def __init__(self, L: sp.csr_matrix):
        self.L = L.tocsr()
        self.has = np.asarray(self.L.getnnz(axis=1)) > 0

    def add_unknown(self, lists: list[tuple[list[int], float]], index: dict[int, int]) -> None:
        """Ajoute une série saisie hors catalogue, avec ses propres listes de séries liées."""
        n = self.L.shape[0]
        row = np.zeros(n + 1, dtype=np.float32)
        for lst, w in lists:
            for r, t in enumerate(lst):
                j = index.get(int(t))
                if j is not None:
                    row[j] += w / (1.0 + r / RANK_DECAY)
        L = sp.vstack([sp.hstack([self.L, sp.csr_matrix((n, 1), dtype=np.float32)]),
                       sp.csr_matrix(row[None, :])]).tocsr()
        self.L = L
        self.has = np.append(self.has, bool(row.any()))

    def scores(self, seed: int) -> np.ndarray:
        direct = self.L[seed].toarray().ravel()
        two = (self.L[seed] @ self.L).toarray().ravel()
        if two.max() > 0 and direct.max() > 0:
            two *= direct.max() / two.max()
        s = direct + TWO_HOPS * two
        s[seed] = 0.0
        return s


def save(path, L: sp.csr_matrix) -> None:
    sp.save_npz(path, L)


def load(path) -> Links:
    return Links(sp.load_npz(path))
