"""Embeddings de texte, calculés en local.

Par défaut : modèle multilingue open source via `fastembed` (ONNX, pas besoin de
PyTorch ni de GPU). Repli : LSA (TF-IDF + SVD) de scikit-learn, sans
téléchargement, utilisé par les tests et si le modèle est indisponible.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from .config import EMB_META, EMB_PATH, EMBED_MODEL, MODEL_DIR
from .text import GENRE_LABELS


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


class FastEmbedder:
    kind = "fastembed"

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts, batch_size=batch_size))))

    def state(self) -> dict:
        return {"kind": self.kind, "model_name": self.model_name}


def _prep(s: str) -> str:
    from .text import strip_accents

    return strip_accents(s.lower())


class LsaEmbedder:
    kind = "lsa"

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.vec = None
        self.svd = None

    def fit(self, texts: list[str]) -> "LsaEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(min_df=1, sublinear_tf=True, preprocessor=_prep)
        x = self.vec.fit_transform(texts)
        k = max(2, min(self.dim, x.shape[1] - 1, x.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(x)
        return self

    def encode(self, texts: list[str], batch_size: int = 0) -> np.ndarray:
        return _normalize(self.svd.transform(self.vec.transform(texts)))

    def state(self) -> dict:
        return {"kind": self.kind, "vec": self.vec, "svd": self.svd, "dim": self.dim}


def movie_text(row: pd.Series) -> str:
    """Texte qui représente un film pour l'embedding."""
    parts = [f"{row['title']}."]
    if row.get("genres"):
        parts.append("Genres : " + ", ".join(GENRE_LABELS.get(g, g) for g in row["genres"]) + ".")
    overview = row.get("overview_fr") or row.get("overview") or ""
    if overview:
        parts.append(overview)
    kws = list(row.get("keywords") or [])[:12] + list(row.get("tags") or [])[:8]
    if kws:
        parts.append("Mots-clés : " + ", ".join(dict.fromkeys(kws)) + ".")
    return " ".join(parts)


def build_embeddings(cat: pd.DataFrame, backend: str = "auto") -> np.ndarray:
    texts = [movie_text(r) for _, r in cat.iterrows()]
    emb = None
    if backend in ("auto", "fastembed"):
        try:
            model = FastEmbedder()
            print(f"Embeddings avec {model.model_name} ({len(texts)} films) …")
            emb = model.encode(texts)
            state = model.state()
        except Exception as e:  # pas de réseau, modèle introuvable…
            if backend == "fastembed":
                raise
            print(f"⚠ fastembed indisponible ({e}) : repli sur LSA.")
    if emb is None:
        model = LsaEmbedder().fit(texts)
        emb = model.encode(texts)
        state = model.state()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, emb.astype(np.float32))
    with open(EMB_META, "wb") as f:
        pickle.dump(state, f)
    return emb


def load_embedder():
    with open(EMB_META, "rb") as f:
        st = pickle.load(f)
    if st["kind"] == "fastembed":
        return FastEmbedder(st["model_name"])
    m = LsaEmbedder(st["dim"])
    m.vec, m.svd = st["vec"], st["svd"]
    return m
