"""TV show "collaborative" part: a graph of related shows.

There is no large enough public dataset of TV show ratings, so we rely on lists of
related shows:
  - Trakt: computed from what its users watch (weight 1);
  - TMDB "recommendations": from its users' activity (weight 0.5).
The higher a show is in a list, the more the link counts. The graph is made half
symmetric (if A leads to B, B leads a little to A), and two-step links (friends of
friends) are added with a lower weight, to separate more shows.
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
        """Add a show entered from outside the catalog, with its own lists of related shows."""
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
