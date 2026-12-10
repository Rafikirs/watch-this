"""Source A : similarité sémantique (embeddings) avec la demande."""
from __future__ import annotations

import numpy as np


def query_vector(emb: np.ndarray, q_text_vec: np.ndarray | None, seeds: list[int]) -> np.ndarray | None:
    """Vecteur de requête : la description, complétée par les films saisis.

    Sans description, on prend le centre des films saisis.
    """
    parts = []
    if q_text_vec is not None:
        parts.append(q_text_vec)
    if seeds:
        centroid = emb[seeds].mean(axis=0)
        # La description reste prioritaire : les films la précisent.
        parts.append(centroid * (0.5 if q_text_vec is not None else 1.0))
    if not parts:
        return None
    v = np.sum(parts, axis=0)
    return v / max(np.linalg.norm(v), 1e-8)


def scores(emb: np.ndarray, qv: np.ndarray | None) -> np.ndarray | None:
    """Cosinus entre chaque film et la requête (les embeddings sont normalisés)."""
    if qv is None:
        return None
    return emb @ qv
