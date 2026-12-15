"""Vecteurs de style des séries, dans l'espace des étiquettes du Tag Genome.

Il n'existe pas de Tag Genome pour les séries. On apprend donc, sur les films que
le genome couvre, à passer de ce qu'on sait d'un titre à ses scores d'étiquettes :
  - son contenu : embedding du synopsis, genres, mots-clés TMDB (comme pour les films
    récents du mode films) ;
  - ses avis TMDB, quand il y en a : leur embedding moyen, et la fréquence de chaque
    étiquette du genome dans leur texte (« dark », « funny », « slow paced »…). C'est
    l'idée du Tag Genome d'origine, construit en partie à partir des avis.
Puis on applique ces modèles aux séries. Le résultat est enregistré au même format
que les vecteurs des films, et se lit avec la même classe (sources.style.Style).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from ..sources.style import Features, fit_ridge, profile_corr
from ..text import norm

CHUNK_CHARS = 500
MAX_CHUNKS = 6


def review_chunks(reviews: list[str]) -> list[str]:
    out = []
    for r in reviews:
        r = " ".join(r.split())
        for k in range(0, len(r), CHUNK_CHARS):
            out.append(r[k:k + CHUNK_CHARS])
            if len(out) >= MAX_CHUNKS:
                return out
    return out


def review_embeddings(embedder, reviews: list[list[str]], dim: int) -> np.ndarray:
    """Embedding moyen des avis de chaque titre (zéros sans avis)."""
    chunks, owner = [], []
    for i, rv in enumerate(reviews):
        for c in review_chunks(rv):
            chunks.append(c)
            owner.append(i)
    R = np.zeros((len(reviews), dim), dtype=np.float32)
    if chunks:
        E = embedder.encode(chunks)
        owner = np.array(owner)
        np.add.at(R, owner, E)
        counts = np.bincount(owner, minlength=len(reviews)).astype(np.float32)
        R /= np.maximum(counts, 1)[:, None]
    return R


class TagCounter:
    """Fréquence des étiquettes du genome dans le texte des avis (n-grammes de 1 à 3 mots)."""

    def __init__(self, tags: list[str]):
        self.index: dict[str, list[int]] = {}
        for j, t in enumerate(tags):
            self.index.setdefault(norm(t), []).append(j)
        self.n = len(tags)

    def __call__(self, reviews: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(reviews), self.n), dtype=np.float32)
        for i, rv in enumerate(reviews):
            words = norm(" ".join(rv)).split()
            if not words:
                continue
            grams = Counter(words)
            grams.update(" ".join(words[k:k + 2]) for k in range(len(words) - 1))
            grams.update(" ".join(words[k:k + 3]) for k in range(len(words) - 2))
            scale = 1000.0 / len(words)
            for g, c in grams.items():
                for j in self.index.get(g, ()):
                    X[i, j] = np.log1p(c * scale)
        return X


def _review_features(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.hstack([R, 0.5 * T])


def train(film_cat: pd.DataFrame, film_emb: np.ndarray, film_style: dict, film_reviews: list[list[str]],
          embedder) -> tuple[dict, dict]:
    """Modèles « contenu seul » et « contenu + avis », appris sur les films mesurés."""
    tags = list(film_style["tags"])
    S = film_style["S"].astype(np.float32)
    measured = film_style["measured"].astype(bool)
    feats = Features(list(film_style["keywords"]))
    counter = TagCounter(tags)

    Xc = feats.content(film_emb, list(film_cat.genres), list(film_cat.keywords))
    (Wc, mxc, myc), lam_c, q_c = fit_ridge(Xc[measured], S[measured])
    report = {"films_measured": int(measured.sum()), "content_corr": round(q_c, 3)}

    has_rev = np.array([len(r) > 0 for r in film_reviews])
    tr = measured & has_rev
    model_r = None
    report["films_with_reviews"] = int(tr.sum())
    if tr.sum() > 200:
        idx = np.flatnonzero(tr)
        R = review_embeddings(embedder, [film_reviews[i] for i in idx], film_emb.shape[1])
        T = counter([film_reviews[i] for i in idx])
        Xr = np.hstack([Xc[idx], _review_features(R, T)])
        (Wr, mxr, myr), lam_r, q_r = fit_ridge(Xr, S[idx])
        # même films, contenu seul, pour comparer à armes égales
        _, _, q_c_same = fit_ridge(Xc[idx], S[idx])
        model_r = (Wr, mxr, myr)
        report.update(reviews_corr=round(q_r, 3), content_corr_same_films=round(q_c_same, 3))
    models = {"tags": tags, "features": feats, "counter": counter, "content": (Wc, mxc, myc),
              "reviews": model_r}
    return models, report


def predict(models: dict, emb: np.ndarray, genres: list, keywords: list, reviews: list[list[str]],
            embedder) -> np.ndarray:
    Xc = models["features"].content(emb, genres, keywords)
    Wc, mxc, myc = models["content"]
    S = (Xc - mxc) @ Wc + myc
    has_rev = np.array([len(r) > 0 for r in reviews])
    if models["reviews"] is not None and has_rev.any():
        idx = np.flatnonzero(has_rev)
        R = review_embeddings(embedder, [reviews[i] for i in idx], emb.shape[1])
        T = models["counter"]([reviews[i] for i in idx])
        Wr, mxr, myr = models["reviews"]
        S[idx] = (np.hstack([Xc[idx], _review_features(R, T)]) - mxr) @ Wr + myr
    return np.clip(S, 0.0, 1.0)


def save(path, S: np.ndarray, models: dict) -> None:
    """Même format que les vecteurs de style des films (lisible par sources.style.Style)."""
    Wc, mxc, myc = models["content"]
    np.savez_compressed(path, S=S.astype(np.float16), measured=np.zeros(len(S), dtype=bool),
                        tags=np.array(models["tags"]),
                        keywords=np.array(models["features"].keywords, dtype=object),
                        Wc=Wc.astype(np.float16), mxc=mxc, myc=myc)


__all__ = ["train", "predict", "save", "profile_corr"]
