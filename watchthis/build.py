"""Builds the data and models, in one command.

    python -m watchthis.build all                 # MovieLens 32M + TMDB if a key is set
    python -m watchthis.build all --dataset small # quick version (~9,000 movies, 100,000 ratings)
    python -m watchthis.build all --synthetic     # made-up data, no network
    python -m watchthis.build style               # run a single step

The style step downloads the MovieLens Tag Genome 2021 (1.8 GB, once) and keeps
only scores/glmer.csv and raw/metadata.json, in data/raw.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config

STEPS = ["catalog", "embed", "als", "style", "eval"]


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

            # MovieLens stops at its release date: add recent TMDB movies.
            after = int(cat.year.max()) - 1
            extra = recent_extras(after, args.tmdb_extra, exclude=set(cat.tmdb_id.dropna().astype(int)))
            if len(extra):
                # scale TMDB vote counts to the MovieLens rating counts of recent movies
                ref = cat.n_ratings[cat.year >= after - 4].quantile(0.9)
                scale = ref / max(extra.n_ratings.quantile(0.9), 1)
                extra["n_ratings"] = np.maximum((extra.n_ratings * scale).round(), 1).astype(int)
            print(f"+ {len(extra)} TMDB movies released since {after} (recommendable, no MovieLens ratings).")
            cat = pd.concat([cat, extra], ignore_index=True)
    m = 50 if not args.synthetic else 5
    gmean = float(ratings.rating.mean())
    cat["bayes_rating"] = (cat.n_ratings * cat.mean_rating + m * gmean) / (cat.n_ratings + m)
    if "source" not in cat:
        cat["source"] = "movielens"
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cat.reset_index(drop=True).to_pickle(config.CATALOG_PATH)
    ratings.to_pickle(config.RATINGS_PATH)
    print(f"Catalog: {len(cat)} movies, {len(ratings)} ratings, "
          f"{int(cat.get('enriched', pd.Series([False])).sum())} enriched by TMDB.")


def step_embed(args) -> None:
    from .embed import build_embeddings

    cat = pd.read_pickle(config.CATALOG_PATH)
    emb = build_embeddings(cat, backend="lsa" if args.synthetic else args.embedder)
    print(f"Embeddings: {emb.shape}")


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
    print(f"ALS on {train_r.user_id.nunique()} users ({len(held)} held out for evaluation)…")
    Y = train(train_r, len(cat), index, factors=factors)
    np.savez(config.ALS_PATH, item_factors=Y, heldout_users=held)


def step_style(args) -> None:
    from .sources.style import build, find_genome, save

    cat = pd.read_pickle(config.CATALOG_PATH)
    emb = np.load(config.EMB_PATH)
    als = np.load(config.ALS_PATH)["item_factors"] if config.ALS_PATH.exists() else None
    if args.synthetic:
        from .synthetic import genome

        path = config.RAW_DIR / "genome_synth" / "glmer.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        genome(cat).to_csv(path, index=False)
    else:
        path = find_genome(config.RAW_DIR)
        if path is None:
            from .data.genome import download

            path = download(config.RAW_DIR)
    meta = next(iter(sorted(path.parent.parent.glob("**/metadata.json"))), None)
    state = build(cat, emb, als, path, meta)
    save(state, config.STYLE_PATH)
    r = state["report"]
    print(f"Style: {r['tags']} tags ({r['person_tags_removed']} people's names and "
          f"{r['judgement_tags_removed']} judgements removed), {r['measured']} movies measured, "
          f"{r['predicted_with_als']} estimated with their ratings, "
          f"{r['predicted_content_only']} estimated from their content only.")
    print(f"Estimation quality (correlation with the measured profile, held-out movies): "
          f"content only {r['content_corr']}, content + ratings {r.get('als_corr', '-')}")
    config.METRICS_PATH.write_text(json.dumps({"style": r}, indent=2, ensure_ascii=False), encoding="utf-8")


def step_eval(args) -> None:
    from .evaluate import evaluate, print_report
    from .recommender import Recommender

    rec = Recommender.load()
    ratings = pd.read_pickle(config.RATINGS_PATH)
    held = np.load(config.ALS_PATH)["heldout_users"]
    report = evaluate(rec, ratings, held, n_users=100 if args.synthetic else args.eval_users)
    print_report(report)
    metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8")) if config.METRICS_PATH.exists() else {}
    metrics["eval"] = report
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["all", *STEPS])
    p.add_argument("--dataset", choices=["small", "32m"], default="32m")
    p.add_argument("--min-ratings", type=int, default=None,
                   help="keep movies with at least N ratings (default: 50 for 32m, 5 for small)")
    p.add_argument("--synthetic", action="store_true", help="made-up data, to test without network")
    p.add_argument("--embedder", choices=["auto", "fastembed", "lsa"], default="auto")
    p.add_argument("--factors", type=int, default=64)
    p.add_argument("--tmdb-extra", type=int, default=3000,
                   help="recent TMDB movies to add to the catalog (0 for none; TMDB key required)")
    p.add_argument("--eval-users", type=int, default=400, help="held-out users for the evaluation")
    args = p.parse_args(argv)
    steps = STEPS if args.step == "all" else [args.step]
    for s in steps:
        t0 = time.time()
        print(f"\n=== {s} ===")
        globals()[f"step_{s}"](args)
        print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
