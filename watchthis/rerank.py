"""Reclasseur croisé local (cross-encoder), appliqué aux premiers résultats.

Les embeddings comparent deux vecteurs calculés séparément ; un reclasseur croisé
lit la description et la fiche du film *ensemble* et juge leur adéquation, ce qui
est bien plus fin (« maison hantée » vs un film de maison hantée parodique, par
exemple). Il est trop lent pour tout le catalogue, donc on ne l'applique qu'aux
N_RERANK premiers films du classeur LightGBM, et seulement quand il y a une
description. Ce n'est pas un LLM génératif : il ne produit qu'un score.

Modèle exécuté en local via `fastembed` (ONNX, sans GPU), téléchargé au premier
usage. `WATCHTHIS_RERANKER=off` le désactive ; s'il ne se charge pas, le site
fonctionne sans.
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
N_RERANK = 30          # films relus par le reclasseur (~2 s sur un processeur courant)
WEIGHT = 1.0           # poids du reclasseur face au classeur (scores centrés-réduits)
MAX_CHARS = 700        # longueur de la fiche envoyée au reclasseur


def doc_text(row, genre_labels: dict) -> str:
    genres = ", ".join(genre_labels.get(g, g) for g in row["genres"])
    overview = row.get("overview_fr") or row.get("overview") or ""
    kws = ", ".join(list(row.get("keywords") or [])[:10])
    parts = [str(row["title"]), f"({genres})" if genres else "", overview, f"Mots-clés : {kws}." if kws else ""]
    return " ".join(p for p in parts if p)[:MAX_CHARS]


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name)

    def scores(self, query: str, docs: list[str]) -> np.ndarray:
        return np.asarray(list(self._model.rerank(query, docs, batch_size=8)), dtype=np.float64)


def load() -> Reranker | None:
    name = os.environ.get("WATCHTHIS_RERANKER", DEFAULT_MODEL)
    if name.lower() in ("", "0", "off", "non", "none"):
        return None
    try:
        return Reranker(name)
    except Exception as e:  # pas de réseau au premier lancement, DLL bloquée…
        print(f"⚠ Reclasseur {name} indisponible ({type(e).__name__}: {str(e)[:120]}) : on s'en passe.")
        return None


def rerank(scores: np.ndarray, cross: np.ndarray, top: np.ndarray, weight: float | None = None) -> np.ndarray:
    """Nouveaux scores : les `top` premiers sont reclassés, ils restent devant les autres."""
    out = np.asarray(scores, dtype=np.float64).copy()
    if len(top) < 2:
        return out
    weight = WEIGHT if weight is None else weight
    combined = _z(out[top]) + weight * _z(np.asarray(cross, dtype=np.float64))
    rest = np.setdiff1d(np.arange(len(out)), top)
    floor = out[rest].max() if len(rest) else 0.0
    out[top] = floor + 1.0 + (combined - combined.min())
    return out
