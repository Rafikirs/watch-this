"""Ressemblance de style à partir du Tag Genome de MovieLens.

Le Tag Genome 2021 donne, pour environ 9 700 films, un score de 0 à 1 sur
1 084 étiquettes (« feel-good », « atmospheric », « dark », « quirky »,
« twist ending »…). Chaque film devient un vecteur de style, et deux films se
ressemblent si leurs vecteurs (centrés) sont proches au sens du cosinus.

Les étiquettes qui sont des noms de personnes (« tom hanks », « quentin
tarantino ») sont retirées : réalisateurs et acteurs ne doivent pas décider de
la ressemblance.

Pour les films que le genome ne couvre pas (films récents, films TMDB, films
saisis à la volée), on estime leur vecteur par régression ridge à partir de ce
qu'on sait d'eux :
  - contenu : embedding du synopsis, genres, mots-clés TMDB ;
  - et, s'ils ont des notes MovieLens, leurs facteurs ALS.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..text import GENRE_LABELS, norm

GENRES = sorted(GENRE_LABELS)
MIN_KW_DF = 5          # mots-clés gardés : présents dans au moins 5 films
MAX_KW = 4000
RIDGE_LAMBDAS = (1.0, 3.0, 10.0, 30.0, 100.0)
PREDICTED_TRUST = 0.9  # un vecteur estimé compte un peu moins qu'un vecteur mesuré
# Étiquettes d'un seul mot qui désignent une personne (les noms complets sont repérés seuls ;
# un seul mot comme « mars » ou « dragon » serait trop ambigu).
SINGLE_NAME_TAGS = {"almodovar", "arnold", "gilliam", "hitchcock", "kubrick", "kurosawa", "lynch",
                    "miyazaki", "shakespeare", "spielberg", "tarantino", "coen bros", "coen brothers",
                    "depp & burton", "francis ford copolla", "sophia coppola", "jay and silent bob",
                    "view askew"}
# Étiquettes qui jugent le film (qualité, prix, classements) ou parlent de la série,
# pas de son style : elles rapprochaient Alien de Die Hard (« 70mm », « masterpiece »).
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


# ---------------------------------------------------------------- lecture du genome
def find_genome(raw_dir: Path) -> Path | None:
    """Chemin de scores/glmer.csv sous data/raw (où que l'archive l'ait extrait)."""
    hits = sorted(raw_dir.glob("**/glmer.csv")) if raw_dir.exists() else []
    return hits[0] if hits else None


def read_genome(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Tableau films × étiquettes (index = item_id MovieLens) et noms d'étiquettes."""
    df = pd.read_csv(path, dtype={"tag": str, "item_id": np.int64, "score": np.float32})
    wide = df.pivot(index="item_id", columns="tag", values="score").fillna(0.0).astype(np.float32)
    return wide, list(wide.columns)


def read_imdb_map(path: Path | None) -> dict[int, int]:
    """item_id -> imdbId (numérique) à partir de raw/metadata.json, s'il est là."""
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
    """Étiquettes qui sont des noms de réalisateurs, scénaristes ou acteurs du catalogue."""
    names: set[str] = set()
    for col in ("directors", "writers", "cast"):
        if col in cat:
            for lst in cat[col]:
                names.update(norm(x) for x in lst)
    return {t for t in tags if (" " in norm(t) and norm(t) in names) or norm(t) in SINGLE_NAME_TAGS}


def align(cat: pd.DataFrame, wide: pd.DataFrame, imdb_map: dict[int, int]) -> np.ndarray:
    """Pour chaque film du catalogue, la ligne du genome (ou -1)."""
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


# ---------------------------------------------------------------- variables d'estimation
class Features:
    """Variables de contenu d'un film : embedding, genres, mots-clés (sac de mots)."""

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
                if g in GENRES:
                    G[r, GENRES.index(g)] = 1.0
            hits = [self.kw_index[k] for k in kws if k in self.kw_index]
            if hits:
                K[r, hits] = 1.0 / np.sqrt(len(hits))
        return np.hstack([emb.astype(np.float32), 0.5 * G, K])


def ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Régression ridge multi-sorties : renvoie (W, moyenne de X, moyenne de Y)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = (X - mx).astype(np.float64), (Y - my).astype(np.float64)
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return W.astype(np.float32), mx.astype(np.float32), my.astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> tuple[tuple, float, float]:
    """Choisit λ sur 20 % des films mis de côté ; renvoie le modèle refait sur tout, λ et la qualité."""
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
    """Corrélation moyenne, film par film, entre profil estimé et profil mesuré (centrés)."""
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


# ---------------------------------------------------------------- utilisation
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
        """Film saisi hors catalogue : vecteur de style estimé depuis son contenu."""
        x = self.features.content(emb[None, :], [genres], [keywords])
        s = np.clip((x - self.mxc) @ self.Wc + self.myc, 0.0, 1.0)
        self.S = np.vstack([self.S, s.astype(np.float32)])
        self.measured = np.append(self.measured, False)
        v = s - self.mean
        self.V = np.vstack([self.V, v / (np.linalg.norm(v) + 1e-9)])
        self.trust = np.append(self.trust, PREDICTED_TRUST).astype(np.float32)

    def similarity(self, seed: int) -> np.ndarray:
        """Cosinus de style entre un film saisi et tous les films (un peu réduit si estimé)."""
        return (self.V @ self.V[seed]) * self.trust

    def shared_tags(self, a: int, b: int, k: int = 3) -> list[str]:
        """Étiquettes les plus marquées à la fois chez a et chez b (pour expliquer)."""
        both = np.minimum(self.S[a], self.S[b]) - self.mean
        top = np.argsort(-both)[:k]
        return [self.tags[t] for t in top if both[t] > 0.1]
