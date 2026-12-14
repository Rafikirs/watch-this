"""Construction des données et modèles, en une commande.

    python -m watchthis.build all                 # MovieLens 32M + TMDB si clé
    python -m watchthis.build all --dataset small # version rapide (~9 000 films, 100 000 notes)
    python -m watchthis.build all --synthetic     # données inventées, sans réseau
    python -m watchthis.build ranker              # ne refaire qu'une étape
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config

STEPS = ["catalog", "embed", "keywords", "als", "graph", "ranker"]


def step_catalog(args) -> None:
    if args.synthetic:
        from .synthetic import make

        cat, ratings = make()
    else:
        from .data.movielens import download, load_movielens
        from .data.tmdb import api_key, enrich

        folder = download(args.dataset)
        min_r = args.min_ratings if args.min_ratings is not None else (5 if args.dataset == "small" else 50)
        cat, ratings = load_movielens(folder, min_r)
        cat = enrich(cat)
        cat["source"] = "movielens"
        if args.tmdb_extra and api_key():
            from .data.tmdb import recent_extras

            # MovieLens s'arrête à sa date de publication : on complète avec les films TMDB récents.
            after = int(cat.year.max()) - 1
            extra = recent_extras(after, args.tmdb_extra, exclude=set(cat.tmdb_id.dropna().astype(int)))
            if len(extra):
                # mettre le nombre de votes TMDB à l'échelle des notes MovieLens des films récents
                ref = cat.n_ratings[cat.year >= after - 4].quantile(0.9)
                scale = ref / max(extra.n_ratings.quantile(0.9), 1)
                extra["n_ratings"] = np.maximum((extra.n_ratings * scale).round(), 1).astype(int)
            print(f"+ {len(extra)} films TMDB sortis depuis {after} (recommandables, sans notes MovieLens).")
            cat = pd.concat([cat, extra], ignore_index=True)
    m = 50 if not args.synthetic else 5
    gmean = float(ratings.rating.mean())
    cat["bayes_rating"] = (cat.n_ratings * cat.mean_rating + m * gmean) / (cat.n_ratings + m)
    if "source" not in cat:
        cat["source"] = "movielens"
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cat.reset_index(drop=True).to_pickle(config.CATALOG_PATH)
    ratings.to_pickle(config.RATINGS_PATH)
    print(f"Catalogue : {len(cat)} films, {len(ratings)} notes, "
          f"{int(cat.get('enriched', pd.Series([False])).sum())} enrichis par TMDB.")


def step_embed(args) -> None:
    from .embed import build_embeddings

    cat = pd.read_pickle(config.CATALOG_PATH)
    emb = build_embeddings(cat, backend="lsa" if args.synthetic else args.embedder)
    print(f"Embeddings : {emb.shape}")


def _heldout_users(ratings: pd.DataFrame, seed: int = 0) -> np.ndarray:
    users = ratings.user_id.unique()
    rng = np.random.default_rng(seed)
    n = min(max(int(len(users) * 0.1), 50), 5000)
    return np.sort(rng.choice(users, size=min(n, len(users) // 2), replace=False))


def step_als(args) -> None:
    from .sources.collaborative import train

    cat = pd.read_pickle(config.CATALOG_PATH)
    ratings = pd.read_pickle(config.RATINGS_PATH)
    held = _heldout_users(ratings)
    train_r = ratings[~ratings.user_id.isin(held)]
    index = {int(m): i for i, m in enumerate(cat.movie_id)}
    factors = 32 if args.synthetic else args.factors
    print(f"ALS sur {train_r.user_id.nunique()} utilisateurs ({len(held)} mis de côté pour LightGBM) …")
    Y = train(train_r, len(cat), index, factors=factors)
    np.savez(config.ALS_PATH, item_factors=Y, heldout_users=held)


def step_keywords(args) -> None:
    from .embed import load_embedder
    from .sources.keywords import build, save

    cat = pd.read_pickle(config.CATALOG_PATH)
    state = build(cat, load_embedder())
    save(state, config.KEYWORDS_PATH)
    print(f"Mots-clés : {len(state['vocab'])} encodés, {state['M'].nnz} liens films ↔ mots-clés.")


def step_graph(args) -> None:
    from .sources.graph import build

    cat = pd.read_pickle(config.CATALOG_PATH)
    M, ents, idf = build(cat)
    sp.save_npz(config.GRAPH_PATH, M)
    pd.DataFrame({"name": ents, "idf": idf}).to_pickle(config.GRAPH_META)
    print(f"Graphe : {M.shape[0]} films, {M.shape[1]} entités, {M.nnz} liens.")


def step_ranker(args) -> None:
    from .recommender import N_CANDIDATES, Recommender
    from .train_ranker import train

    for p_ in (config.RANKER_PATH, config.RANKER_FALLBACK_PATH):
        p_.unlink(missing_ok=True)  # on simule les requêtes sans ancien classeur
    rec = Recommender.load()
    ratings = pd.read_pickle(config.RATINGS_PATH)
    held = np.load(config.ALS_PATH)["heldout_users"]
    n_q = min(args.queries, 600) if args.synthetic else args.queries
    report = train(rec, ratings, held, n_queries=n_q, debias=args.debias)
    print(f"Rappel des candidats (films du thème parmi les {N_CANDIDATES}) : {report['candidate_recall']:.1%}")
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["all", *STEPS])
    p.add_argument("--dataset", choices=["small", "32m"], default="32m")
    p.add_argument("--min-ratings", type=int, default=None,
                   help="garder les films avec au moins N notes (défaut : 50 pour 32m, 5 pour small)")
    p.add_argument("--synthetic", action="store_true", help="données inventées, pour tester sans réseau")
    p.add_argument("--embedder", choices=["auto", "fastembed", "lsa"], default="auto")
    p.add_argument("--factors", type=int, default=64)
    p.add_argument("--tmdb-extra", type=int, default=3000,
                   help="films TMDB récents à ajouter au catalogue (0 pour aucun ; clé TMDB requise)")
    p.add_argument("--queries", type=int, default=3000, help="requêtes simulées pour LightGBM")
    p.add_argument("--debias", type=float, default=1.0,
                   help="0 à 1 : poids donné aux films pertinents peu connus pendant l'entraînement (0 = aucun)")
    args = p.parse_args(argv)
    steps = STEPS if args.step == "all" else [args.step]
    for s in steps:
        t0 = time.time()
        print(f"\n=== {s} ===")
        globals()[f"step_{s}"](args)
        print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
