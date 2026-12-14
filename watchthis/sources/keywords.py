"""Source K : mots de la description ↔ mots-clés des films.

Le modèle d'embeddings compare mal une requête courte (« un film flippant de
maison hantée ») à un long synopsis anglais, mais il est entraîné à reconnaître
deux expressions courtes qui veulent dire la même chose, y compris d'une langue
à l'autre : « maison hantée » ≈ « haunted house ». On encode donc une fois pour
toutes le vocabulaire des mots-clés TMDB et des tags MovieLens ; à chaque
requête, on cherche les mots-clés proches des expressions de la description,
puis on note chaque film par la somme pondérée (IDF) des mots-clés qu'il porte.

Sur 12 descriptions de test, la part des films attendus parmi les 150 premiers
passe de 9 % (embeddings seuls) à 37 % avec cette source.
"""
from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_DF = 2            # un mot-clé porté par un seul film ne relie rien
MAX_TAGS = 15
THRESHOLD = 0.80      # similarité minimale expression ↔ mot-clé (en dessous : bruit)
STOPWORDS = set("""
un une des le la les de du d l au aux en et ou film films movie avec qui que sur pas sans tres bien bon
bonne plutot assez trop peu je j veux voudrais cherche me moi pour ce cette soir regarder voir genre
style truc chose quelque the a an of and or with
""".split())


def film_keywords(keywords, tags) -> set[str]:
    return {k.lower().strip() for k in list(keywords) + list(tags)[:MAX_TAGS] if str(k).strip()}


def build(cat: pd.DataFrame, embedder) -> dict:
    """Vocabulaire, vecteurs des mots-clés et matrice films × mots-clés."""
    per_film = [film_keywords(k, t) for k, t in zip(cat.keywords, cat.tags)]
    df: dict[str, int] = {}
    for s in per_film:
        for k in s:
            df[k] = df.get(k, 0) + 1
    vocab = sorted(k for k, n in df.items() if n >= MIN_DF)
    index = {k: j for j, k in enumerate(vocab)}
    rows, cols = [], []
    for i, s in enumerate(per_film):
        for k in s:
            j = index.get(k)
            if j is not None:
                rows.append(i)
                cols.append(j)
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(cat), len(vocab)))
    idf = np.log(len(cat) / np.array([df[k] for k in vocab], dtype=np.float64)).astype(np.float32)
    vectors = embedder.encode(vocab) if vocab else np.zeros((0, 1), np.float32)
    return {"vocab": vocab, "vectors": np.asarray(vectors, np.float16), "M": M, "idf": idf}


def save(state: dict, path) -> None:
    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)


def phrases(text: str) -> list[str]:
    """Mots, paires et triplets de mots de la description (hors mots vides), et la phrase entière."""
    words = [w for w in re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*|\d{2,4}s?", text.lower())
             if w not in STOPWORDS and len(w) > 2]
    out = list(dict.fromkeys(
        words + [" ".join(words[i:i + 2]) for i in range(len(words) - 1)]
        + [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]))
    if len(words) > 3:
        out.append(" ".join(words))
    return out


class Keywords:
    def __init__(self, state: dict, embedder):
        self.vocab: list[str] = state["vocab"]
        self.V = np.asarray(state["vectors"], np.float32)
        self.M = state["M"].tocsr()
        self.idf = state["idf"]
        self.embedder = embedder
        self.index = {k: j for j, k in enumerate(self.vocab)}

    @classmethod
    def load(cls, path, embedder) -> "Keywords":
        with open(path, "rb") as f:
            return cls(pickle.load(f), embedder)

    def add_unknown(self) -> None:
        """Ligne vide pour un film ajouté à la volée (graine, jamais recommandée)."""
        self.M = sp.vstack([self.M, sp.csr_matrix((1, self.M.shape[1]), dtype=self.M.dtype)]).tocsr()

    def match(self, text: str) -> dict[str, float]:
        """Mots-clés reconnus dans la description, avec leur similarité."""
        ph = phrases(text)
        if not ph or not len(self.vocab):
            return {}
        sims = self.embedder.encode(ph) @ self.V.T
        w = sims.max(axis=0)
        for p in ph:  # correspondance exacte : toujours retenue
            j = self.index.get(p)
            if j is not None:
                w[j] = 1.0
        hits = np.flatnonzero(w >= THRESHOLD)
        return {self.vocab[j]: float(w[j]) for j in hits}

    def scores(self, text: str) -> np.ndarray | None:
        m = self.match(text)
        if not m:
            return None
        w = np.zeros(len(self.vocab), np.float32)
        for k, s in m.items():
            j = self.index[k]
            w[j] = s * self.idf[j]
        sc = np.asarray(self.M @ w).ravel()
        return sc if sc.max() > 0 else None

    def neighbours(self, keyword: str, k: int = 5) -> list[str]:
        """Mots-clés proches (pour varier les descriptions simulées)."""
        j = self.index.get(keyword)
        if j is None:
            return []
        s = self.V @ self.V[j]
        order = np.argsort(-s)[1 : k + 1]
        return [self.vocab[i] for i in order]
