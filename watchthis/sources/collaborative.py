"""Source B : filtrage collaboratif ALS (implicite) appris sur MovieLens.

Les notes ≥ 3,5 deviennent des préférences implicites, avec une confiance qui
croît avec la note. Pour un nouvel utilisateur (les films saisis), on calcule
son vecteur par « fold-in » : un seul pas de moindres carrés, à facteurs films fixés.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

ALPHA = 10.0          # confiance = 1 + ALPHA * (note - 3)
SEED_RATING = 5.0     # un film saisi compte comme un 5/5
# Les films très notés ont des vecteurs ALS plus longs, donc des scores plus hauts :
# sans correction, 99 % du top 20 de B fait partie des 10 % de films les plus notés.
# Diviser par ‖vecteur‖^0,5 double le rappel des films peu connus (4,6 % → 8,8 %
# au rang 100) pour une perte de rappel global de 4 % (0,368 → 0,353), mesuré sur
# MovieLens 32M avec 800 utilisateurs mis de côté.
POP_DAMPING = 0.5


def confidence(r: np.ndarray) -> np.ndarray:
    return 1.0 + ALPHA * (r - 3.0)


def train(ratings: pd.DataFrame, n_items: int, item_index: dict[int, int],
          factors: int = 64, reg: float = 0.05, iterations: int = 15) -> np.ndarray:
    """Renvoie les facteurs films (n_items × factors), alignés sur le catalogue.

    Utilise la bibliothèque `implicit` si elle se charge ; sinon (bibliothèque
    absente, ou DLL bloquée par Windows Smart App Control) une implémentation
    numpy équivalente, un peu plus lente.
    """
    pos = ratings[ratings.rating >= 3.5]
    _, uidx = np.unique(pos.user_id.to_numpy(), return_inverse=True)
    items = pos.movie_id.map(item_index).to_numpy()
    conf = confidence(pos.rating.to_numpy(np.float32)).astype(np.float32)
    ui = sp.csr_matrix((conf, (uidx, items)), shape=(int(uidx.max()) + 1, n_items))
    try:
        from implicit.cpu.als import AlternatingLeastSquares
    except Exception as e:  # ImportError, OSError (DLL bloquée)…
        print(f"  `implicit` indisponible ({type(e).__name__}) : ALS en numpy.")
        return als_numpy(ui, factors=factors, reg=reg, iterations=min(iterations, 10))

    from threadpoolctl import threadpool_limits

    model = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=1.0,
                                    iterations=iterations, random_state=42)
    with threadpool_limits(1, "blas"):  # recommandé par implicit
        model.fit(ui, show_progress=True)
    return np.asarray(model.item_factors, dtype=np.float32)


def _solve_side(C: sp.csr_matrix, Y: np.ndarray, reg: float) -> np.ndarray:
    """Une demi-itération d'ALS implicite (Hu, Koren, Volinsky 2008).

    Pour chaque ligne u : (YᵀY + Yᵤᵀ(Cᵤ − I)Yᵤ + λI) xᵤ = Yᵤᵀ cᵤ
    """
    k = Y.shape[1]
    YtY = Y.T @ Y + reg * np.eye(k, dtype=np.float64)
    X = np.zeros((C.shape[0], k), dtype=np.float32)
    indptr, indices, data = C.indptr, C.indices, C.data
    for u in range(C.shape[0]):
        a, b = indptr[u], indptr[u + 1]
        if a == b:
            continue
        Yu = Y[indices[a:b]].astype(np.float64)
        c = data[a:b].astype(np.float64)
        A = YtY + (Yu.T * (c - 1.0)) @ Yu
        X[u] = np.linalg.solve(A, Yu.T @ c)
    return X


def als_numpy(ui: sp.csr_matrix, factors: int = 64, reg: float = 0.05,
              iterations: int = 10, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Y = (rng.standard_normal((ui.shape[1], factors)) * 0.01).astype(np.float32)
    iu = ui.T.tocsr()
    for it in range(iterations):
        X = _solve_side(ui, Y, reg)
        Y = _solve_side(iu, X, reg)
        print(f"\r  ALS numpy : itération {it + 1}/{iterations}", end="", flush=True)
    print()
    return Y


class Collaborative:
    def __init__(self, item_factors: np.ndarray, reg: float = 0.05):
        self.Y = item_factors
        self.reg = reg
        self.YtY = self.Y.T @ self.Y
        self._norm = np.linalg.norm(self.Y, axis=1)
        self.known = self._norm > 0

    def add_unknown(self) -> None:
        """Ligne vide pour un film hors MovieLens (l'ALS ne sait rien de lui)."""
        self.Y = np.vstack([self.Y, np.zeros((1, self.Y.shape[1]), dtype=self.Y.dtype)])
        self._norm = np.append(self._norm, 0.0)
        self.known = np.append(self.known, False)

    def user_vector(self, seeds: list[int], weights: list[float] | None = None) -> np.ndarray | None:
        seeds = [s for s in seeds if self.known[s]]
        if not seeds:
            return None
        w = np.ones(len(seeds)) if weights is None else np.asarray(weights)[: len(seeds)]
        c = confidence(np.full(len(seeds), SEED_RATING)) * w
        Ys = self.Y[seeds]
        A = self.YtY + (Ys.T * (c - 1.0)) @ Ys + self.reg * np.eye(self.Y.shape[1])
        b = Ys.T @ c
        return np.linalg.solve(A, b).astype(np.float32)

    def scores(self, uvec: np.ndarray | None) -> np.ndarray | None:
        if uvec is None:
            return None
        s = (self.Y @ uvec) / np.maximum(self._norm, 1e-6) ** POP_DAMPING
        s[~self.known] = -np.inf
        return s
