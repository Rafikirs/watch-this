"""Text embeddings, computed locally.

Default: open-source multilingual model through `fastembed` (ONNX, no PyTorch or GPU
needed). Fallback: LSA (TF-IDF + SVD), no download, used by the tests and when the
model is unavailable.
"""
from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd

from .config import EMB_META, EMB_PATH, EMBED_MODEL, MODEL_DIR
from .text import LEGACY_GENRES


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


class LsaEmbedder:
    """TF-IDF + truncated SVD, numpy/scipy only (no other compiled extension)."""

    kind = "lsa"

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.vocab: dict[str, int] = {}
        self.idf = None
        self.components = None

    @staticmethod
    def _tokens(s: str) -> list[str]:
        from .text import strip_accents

        return re.findall(r"(?u)\b\w\w+\b", strip_accents(s.lower()))

    def _tfidf(self, texts: list[str]):
        import scipy.sparse as sp

        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            counts: dict[int, int] = {}
            for tok in self._tokens(t):
                j = self.vocab.get(tok)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append((1.0 + np.log(c)) * self.idf[j])
        x = sp.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(self.vocab)), dtype=np.float64)
        n = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        return sp.diags(1.0 / np.maximum(n, 1e-12)) @ x

    def fit(self, texts: list[str]) -> "LsaEmbedder":
        from scipy.sparse.linalg import svds

        df: dict[str, int] = {}
        for t in texts:
            for tok in set(self._tokens(t)):
                df[tok] = df.get(tok, 0) + 1
        self.vocab = {tok: j for j, tok in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1.0 for t in sorted(df)])
        x = self._tfidf(texts)
        k = max(2, min(self.dim, min(x.shape) - 1))
        _, _, vt = svds(x, k=k, random_state=0)
        self.components = vt
        return self

    def encode(self, texts: list[str], batch_size: int = 0) -> np.ndarray:
        return _normalize(self._tfidf(texts) @ self.components.T)

    def state(self) -> dict:
        return {"kind": self.kind, "dim": self.dim, "vocab": self.vocab, "idf": self.idf,
                "components": self.components}


# The stored embeddings were computed from a French template (genre labels and
# headings below). Titles added at run time must be encoded the same way, so the
# template stays as it is until all embeddings are rebuilt.
EMBED_GENRE_LABELS = {
    "action": "Action", "adventure": "Aventure", "animation": "Animation", "family": "Famille",
    "comedy": "Comédie", "crime": "Policier", "documentary": "Documentaire", "drama": "Drame",
    "fantasy": "Fantastique", "film-noir": "Film noir", "history": "Historique", "horror": "Horreur",
    "musical": "Musical", "mystery": "Mystère", "romance": "Romance", "scifi": "Science-fiction",
    "thriller": "Thriller", "war": "Guerre", "western": "Western",
}


def movie_text(row: pd.Series) -> str:
    """Text that represents a title for the embedding."""
    parts = [f"{row['title']}."]
    if row.get("genres"):
        labels = (EMBED_GENRE_LABELS.get(LEGACY_GENRES.get(g, g), g) for g in row["genres"])
        parts.append("Genres : " + ", ".join(labels) + ".")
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
            print(f"Embeddings with {model.model_name} ({len(texts)} titles)…")
            emb = model.encode(texts)
            state = model.state()
        except Exception as e:  # no network, model not found…
            if backend == "fastembed":
                raise
            print(f"⚠ fastembed unavailable ({e}): falling back to LSA.")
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
    m.vocab, m.idf, m.components = st["vocab"], st["idf"], st["components"]
    return m
