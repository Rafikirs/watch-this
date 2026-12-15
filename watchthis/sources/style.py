"""Style similarity from the MovieLens Tag Genome.

The Tag Genome 2021 scores about 9,700 movies from 0 to 1 on 1,084 tags
("feel-good", "atmospheric", "dark", "quirky", "twist ending"…). Every movie becomes
a style vector, and two movies are alike when their (centred) vectors are close in
cosine terms.

Tags that are people's names ("tom hanks", "quentin tarantino") are removed:
directors and actors must not decide similarity. So are tags that judge the movie
rather than describe it ("masterpiece", "70mm", "oscar…").

For movies the genome does not cover (recent movies, TMDB movies, movies entered
on the fly), the vector is estimated by ridge regression from what we know:
  - content: synopsis embedding, genres, TMDB keywords;
  - and, when they have MovieLens ratings, their ALS factors.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..text import LEGACY_GENRES, norm

# Genre order of the one-hot block. It is part of the saved models (Wc): keep it as is.
GENRES = ["action", "animation", "adventure", "comedy", "crime", "documentary", "drama", "family",
          "fantasy", "film-noir", "war", "history", "horror", "musical", "mystery", "romance", "scifi",
          "thriller", "western"]
MIN_KW_DF = 5          # keywords kept: present in at least 5 movies
MAX_KW = 4000
RIDGE_LAMBDAS = (1.0, 3.0, 10.0, 30.0, 100.0)
PREDICTED_TRUST = 0.9  # an estimated vector counts a bit less than a measured one
# Tags that name a person in a single word or as a nickname (full names are found
# automatically; a single word such as "mars" or "dragon" would be too ambiguous).
SINGLE_NAME_TAGS = {"almodovar", "arnold", "gilliam", "hitchcock", "kubrick", "kurosawa", "lynch",
                    "miyazaki", "shakespeare", "spielberg", "tarantino", "coen bros", "coen brothers",
                    "depp & burton", "francis ford copolla", "sophia coppola", "jay and silent bob",
                    "view askew"}
# Tags that judge the movie (quality, awards, rankings) or talk about the franchise,
# not its style: they brought Alien close to Die Hard ("70mm", "masterpiece").
NOT_STYLE_PREFIXES = ("oscar", "author:", "afi 100", "saturn award")
NOT_STYLE_TAGS = {
    "3d", "70mm", "amazing cinematography", "amazing photography", "awesome", "awesome soundtrack",
    "bad", "bad acting", "bad cgi", "bad ending", "bad plot", "bad science", "bad script", "bad sequel",
    "beautifully filmed", "better than expected", "better than the american version", "book was better",
    "boring", "boring!", "brilliant", "bullshit history", "classic", "crappy sequel", "criterion",
    "directorial debut", "disappointing", "easily confused with other movie(s) (title)", "effects",
    "entertaining", "excellent", "excellent script", "exceptional acting", "franchise", "genius",
    "golden palm", "good", "good acting", "good action", "good dialogue", "good music", "good sequel",
    "good soundtrack", "good story", "great", "great acting", "great cinematography", "great dialogue",
    "great ending", "great movie", "great music", "great soundtrack", "horrible", "imdb top 250",
    "interesting", "lame", "masterpiece", "movielens top pick", "not as good as the first", "not funny",
    "notable soundtrack", "original", "overrated", "perfect", "pg", "pg-13", "plot", "plot holes",
    "pointless", "predictable", "prequel", "remade", "remake", "script", "sequel", "sequels", "series",
    "so bad it's funny", "so bad it's good", "special", "story", "stupid", "stupid as hell", "too long",
    "trilogy", "underrated", "unfunny", "very good", "very interesting", "waste of time",
    "watch the credits", "cinematography", "dialogue",
}


# ---------------------------------------------------------------- reading the genome
def find_genome(raw_dir: Path) -> Path | None:
    """Path of scores/glmer.csv under data/raw (wherever the archive put it)."""
    hits = sorted(raw_dir.glob("**/glmer.csv")) if raw_dir.exists() else []
    return hits[0] if hits else None


def read_genome(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Movies × tags table (index = MovieLens item_id) and tag names."""
    df = pd.read_csv(path, dtype={"tag": str, "item_id": np.int64, "score": np.float32})
    wide = df.pivot(index="item_id", columns="tag", values="score").fillna(0.0).astype(np.float32)
    return wide, list(wide.columns)


def read_imdb_map(path: Path | None) -> dict[int, int]:
    """item_id -> numeric imdbId from raw/metadata.json, when present."""
    if path is None or not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
                out[int(d["item_id"])] = int(str(d.get("imdbId") or "0").lstrip("t") or 0)
            except (ValueError, KeyError, TypeError):
                continue
    return out


def person_tags(tags: list[str], cat: pd.DataFrame) -> set[str]:
    """Tags that are names of directors, writers or actors of the catalog."""
    names: set[str] = set()
    for col in ("directors", "writers", "cast"):
        if col in cat:
            for lst in cat[col]:
                names.update(norm(x) for x in lst)
    return {t for t in tags if (" " in norm(t) and norm(t) in names) or norm(t) in SINGLE_NAME_TAGS}


def align(cat: pd.DataFrame, wide: pd.DataFrame, imdb_map: dict[int, int]) -> np.ndarray:
    """For each catalog movie, its genome row (or -1)."""
    row_of = {int(i): r for r, i in enumerate(wide.index)}
    by_imdb = {}
    if imdb_map:
        by_imdb = {im: row_of[i] for i, im in imdb_map.items() if im and i in row_of}
    out = np.full(len(cat), -1, dtype=np.int64)
    for k, (mid, imdb, src) in enumerate(zip(cat.movie_id, cat.imdb_id, cat.source)):
        im = _imdb_int(imdb)
        if im and im in by_imdb:
            out[k] = by_imdb[im]
        elif src == "movielens" and int(mid) in row_of:
            out[k] = row_of[int(mid)]
    return out


def _imdb_int(x) -> int:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0
    s = re.sub(r"\D", "", str(x))
    return int(s) if s else 0


# ---------------------------------------------------------------- estimation features
class Features:
    """Content features of a title: embedding, genres, keywords (bag of words)."""

    def __init__(self, keywords: list[str]):
        self.keywords = keywords
        self.kw_index = {k: i for i, k in enumerate(keywords)}

    @classmethod
    def fit(cls, cat: pd.DataFrame) -> "Features":
        df = Counter(k for kws in cat.keywords for k in set(kws))
        kws = [k for k, n in df.most_common(MAX_KW) if n >= MIN_KW_DF]
        return cls(kws)

    def content(self, emb: np.ndarray, genres: list, keywords: list) -> np.ndarray:
        n = len(genres)
        G = np.zeros((n, len(GENRES)), dtype=np.float32)
        K = np.zeros((n, len(self.keywords)), dtype=np.float32)
        for r, (gs, kws) in enumerate(zip(genres, keywords)):
            for g in gs:
                g = LEGACY_GENRES.get(g, g)
                if g in GENRES:
                    G[r, GENRES.index(g)] = 1.0
            hits = [self.kw_index[k] for k in kws if k in self.kw_index]
            if hits:
                K[r, hits] = 1.0 / np.sqrt(len(hits))
        return np.hstack([emb.astype(np.float32), 0.5 * G, K])


def ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-output ridge regression: returns (W, mean of X, mean of Y)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = (X - mx).astype(np.float64), (Y - my).astype(np.float64)
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return W.astype(np.float32), mx.astype(np.float32), my.astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> tuple[tuple, float, float]:
    """Pick λ on 20% held-out movies; return the model refitted on everything, λ and the quality."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    cut = int(len(X) * 0.8)
    tr, va = perm[:cut], perm[cut:]
    best = (-np.inf, RIDGE_LAMBDAS[0])
    for lam in RIDGE_LAMBDAS:
        W, mx, my = ridge(X[tr], Y[tr], lam)
        q = profile_corr((X[va] - mx) @ W + my, Y[va])
        if q > best[0]:
            best = (q, lam)
    return ridge(X, Y, best[1]), best[1], best[0]


def profile_corr(P: np.ndarray, Y: np.ndarray) -> float:
    """Mean per-movie correlation between estimated and measured (centred) profiles."""
    mu = Y.mean(0)
    a, b = P - mu, Y - mu
    num = (a * b).sum(1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9
    return float(np.mean(num / den))


# ---------------------------------------------------------------- construction
def build(cat: pd.DataFrame, emb: np.ndarray, als: np.ndarray | None,
          genome_path: Path, metadata_path: Path | None = None) -> dict:
    wide, tags = read_genome(genome_path)
    drop = person_tags(tags, cat)
    not_style = {t for t in tags if t in NOT_STYLE_TAGS or t.startswith(NOT_STYLE_PREFIXES)}
    drop |= not_style
    keep = [t for t in tags if t not in drop]
    wide = wide[keep]
    rows = align(cat, wide, read_imdb_map(metadata_path))
    measured = rows >= 0
    T = len(keep)
    S = np.zeros((len(cat), T), dtype=np.float32)
    S[measured] = wide.to_numpy()[rows[measured]]

    feats = Features.fit(cat)
    Xc = feats.content(emb, list(cat.genres), list(cat.keywords))
    (Wc, mxc, myc), lam_c, q_c = fit_ridge(Xc[measured], S[measured])
    report = {"tags": T, "person_tags_removed": len(drop - not_style), "judgement_tags_removed": len(not_style),
              "measured": int(measured.sum()),
              "content_lambda": lam_c, "content_corr": round(q_c, 3)}

    has_als = np.zeros(len(cat), dtype=bool)
    model_a = None
    if als is not None:
        has_als = np.linalg.norm(als, axis=1) > 0
        Xa = np.hstack([Xc, als.astype(np.float32)])
        tr = measured & has_als
        if tr.sum() > 100:
            (Wa, mxa, mya), lam_a, q_a = fit_ridge(Xa[tr], S[tr])
            model_a = (Wa, mxa, mya)
            report.update(als_lambda=lam_a, als_corr=round(q_a, 3))

    todo = ~measured
    if model_a is not None:
        m = todo & has_als
        S[m] = (Xa[m] - model_a[1]) @ model_a[0] + model_a[2]
        todo &= ~has_als
    S[todo] = (Xc[todo] - mxc) @ Wc + myc
    np.clip(S, 0.0, 1.0, out=S)
    report["predicted_with_als"] = int((~measured & has_als).sum()) if model_a is not None else 0
    report["predicted_content_only"] = int(todo.sum())
    return {"S": S.astype(np.float16), "measured": measured, "tags": keep,
            "keywords": feats.keywords, "Wc": Wc.astype(np.float16), "mxc": mxc, "myc": myc,
            "report": report}


def save(state: dict, path: Path) -> None:
    np.savez_compressed(path, S=state["S"], measured=state["measured"], tags=np.array(state["tags"]),
                        keywords=np.array(state["keywords"], dtype=object), Wc=state["Wc"],
                        mxc=state["mxc"], myc=state["myc"])


# ---------------------------------------------------------------- use
class Style:
    def __init__(self, S: np.ndarray, measured: np.ndarray, tags: list[str], features: Features,
                 Wc: np.ndarray, mxc: np.ndarray, myc: np.ndarray):
        self.S = S.astype(np.float32)
        self.measured = measured.astype(bool)
        self.tags = tags
        self.features = features
        self.Wc, self.mxc, self.myc = Wc.astype(np.float32), mxc, myc
        self._reindex()

    @classmethod
    def load(cls, path: Path) -> "Style":
        z = np.load(path, allow_pickle=True)
        return cls(z["S"], z["measured"], list(z["tags"]), Features(list(z["keywords"])),
                   z["Wc"], z["mxc"], z["myc"])

    def _reindex(self) -> None:
        self.mean = self.S[self.measured].mean(0) if self.measured.any() else self.S.mean(0)
        V = self.S - self.mean
        self.V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
        self.trust = np.where(self.measured, 1.0, PREDICTED_TRUST).astype(np.float32)

    def add_film(self, emb: np.ndarray, genres: list, keywords: list) -> None:
        """Title entered from outside the catalog: style vector estimated from its content."""
        x = self.features.content(emb[None, :], [genres], [keywords])
        s = np.clip((x - self.mxc) @ self.Wc + self.myc, 0.0, 1.0)
        self.S = np.vstack([self.S, s.astype(np.float32)])
        self.measured = np.append(self.measured, False)
        v = s - self.mean
        self.V = np.vstack([self.V, v / (np.linalg.norm(v) + 1e-9)])
        self.trust = np.append(self.trust, PREDICTED_TRUST).astype(np.float32)

    def similarity(self, seed: int) -> np.ndarray:
        """Style cosine between a liked title and all titles (slightly reduced when estimated)."""
        return (self.V @ self.V[seed]) * self.trust

    def shared_tags(self, a: int, b: int, k: int = 3) -> list[str]:
        """Tags most present in both a and b (to explain a recommendation)."""
        both = np.minimum(self.S[a], self.S[b]) - self.mean
        top = np.argsort(-both)[:k]
        return [self.tags[t] for t in top if both[t] > 0.1]
