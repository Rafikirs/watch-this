"""Vérification automatique sur des utilisateurs MovieLens mis de côté (jamais vus par l'ALS).

Pour chaque utilisateur : 1 à 3 films qu'il a aimés servent de graines, on regarde
si les 24 films proposés font partie de ses autres films aimés. On mesure aussi :
  - la ressemblance de style moyenne entre chaque film proposé et la graine la plus
    proche (pour vérifier qu'aucune reco « hors sujet » ne passe) ;
  - la part de films « hors sujet » (cosinus de style < MIN_STYLE) ;
  - la part de découvertes.

Attention : « l'utilisateur a aussi aimé » n'est pas « ça ressemble ». Le
collaboratif seul a forcément un meilleur rappel ; ce qu'on veut, c'est garder un
rappel proche tout en restant cohérent en style.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import recommender as R

N_SHOW = 24


def sample_queries(rec: R.Recommender, ratings: pd.DataFrame, users: np.ndarray, n_users: int = 400,
                   seed: int = 0) -> list[tuple[list[int], set[int]]]:
    rng = np.random.default_rng(seed)
    pos = ratings[(ratings.rating >= 4.0) & ratings.user_id.isin(users)]
    pos = pos.assign(idx=pos.movie_id.map(rec.id_to_idx)).dropna(subset=["idx"])
    groups = [g.idx.astype(int).to_numpy() for _, g in pos.groupby("user_id") if 8 <= len(g) <= 400]
    rng.shuffle(groups)
    out = []
    for liked in groups[:n_users]:
        k = int(rng.integers(1, 4))
        seeds = list(rng.choice(liked, size=k, replace=False))
        out.append(([int(s) for s in seeds], set(int(i) for i in liked) - set(seeds)))
    return out


def _metrics(rec: R.Recommender, seeds: list[int], top: np.ndarray, targets: set[int]) -> dict:
    hits = sum(int(i) in targets for i in top)
    if len(top):
        sims = np.max(np.stack([rec.style.similarity(s)[top] for s in seeds]), axis=0)
    else:
        sims = np.zeros(0)
    return {
        "recall": hits / max(min(N_SHOW, len(targets)), 1),
        "precision": hits / N_SHOW,
        "style": float(sims.mean()) if len(sims) else 0.0,
        "off_topic": float((sims < R.MIN_STYLE).mean()) if len(sims) else 0.0,
        "discoveries": float((~rec.known[top]).mean()) if len(top) else 0.0,
    }


def _top(scores: np.ndarray, rec: R.Recommender, seeds: list[int]) -> np.ndarray:
    s = np.where(~rec._seed_only, scores, -np.inf)
    s[seeds] = -np.inf
    return np.argsort(-s)[:N_SHOW]


def variants(rec: R.Recommender, seeds: list[int]) -> dict[str, np.ndarray]:
    idx, _, _ = rec.rank(seeds)
    out = {"Style + collaboratif (site)": idx[R.mix_known(np.arange(len(idx)), rec.known[idx], N_SHOW)]}
    if rec.collab is not None:
        sb = rec.collab.scores(rec.collab.user_vector(seeds))
        if sb is not None:
            out["Collaboratif seul"] = _top(sb, rec, seeds)
    out["Style seul"] = _top(np.max(np.stack([rec.style.similarity(s) for s in seeds]), axis=0), rec, seeds)
    out["Popularité seule"] = _top(rec.cat.n_ratings.to_numpy(dtype=float), rec, seeds)
    return out


def evaluate(rec: R.Recommender, ratings: pd.DataFrame, users: np.ndarray, n_users: int = 400) -> dict:
    queries = sample_queries(rec, ratings, users, n_users)
    acc: dict[str, list[dict]] = {}
    for seeds, targets in queries:
        for name, top in variants(rec, seeds).items():
            acc.setdefault(name, []).append(_metrics(rec, seeds, top, targets))
    report = {"n_queries": len(queries), "n_show": N_SHOW, "variants": {}}
    for name, rows in acc.items():
        df = pd.DataFrame(rows)
        report["variants"][name] = {k: round(float(df[k].mean()), 4) for k in df.columns}
    return report


def print_report(report: dict) -> None:
    print(f"{report['n_queries']} utilisateurs mis de côté, {report['n_show']} films proposés")
    print(f"{'':30s} {'rappel':>7s} {'précision':>9s} {'style':>6s} {'hors sujet':>10s} {'découvertes':>11s}")
    for name, m in report["variants"].items():
        print(f"{name:30s} {m['recall']:7.3f} {m['precision']:9.3f} {m['style']:6.3f} "
              f"{m['off_topic']:10.1%} {m['discoveries']:11.1%}")
