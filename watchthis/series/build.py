"""Construction des données du mode séries (le mode films doit être construit avant).

    python -m watchthis.series.build all            # tout
    python -m watchthis.series.build all --n 3000   # moins de séries
    python -m watchthis.series.build style          # une seule étape

Étapes : catalog (séries TMDB les plus votées), embed (embeddings des synopsis),
style (vecteurs de style appris sur les films du Tag Genome, à partir du contenu et
des avis), links (séries liées Trakt + TMDB).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from .. import config
from . import paths

STEPS = ["catalog", "embed", "style", "links"]


def step_catalog(args) -> None:
    from . import tmdb_tv

    ids = tmdb_tv.discover(args.n)
    print(f"{len(ids)} séries retenues (les plus votées sur TMDB).")
    tmdb_tv.fetch_series(ids)
    cat = tmdb_tv.load_catalog(ids)
    paths.SERIES_DIR.mkdir(parents=True, exist_ok=True)
    cat.to_pickle(paths.CATALOG_PATH)
    print(f"Catalogue séries : {len(cat)} séries, {int((cat.reviews.map(len) > 0).sum())} avec des avis TMDB.")


def step_embed(args) -> None:
    from ..embed import load_embedder, movie_text

    cat = pd.read_pickle(paths.CATALOG_PATH)
    emb = load_embedder().encode([movie_text(r) for _, r in cat.iterrows()])
    np.save(paths.EMB_PATH, emb.astype(np.float32))
    print(f"Embeddings séries : {emb.shape}")


def step_style(args) -> None:
    from ..embed import load_embedder
    from . import style, tmdb_tv

    if not config.STYLE_PATH.exists():
        raise SystemExit("Vecteurs de style des films absents : lance d'abord `python -m watchthis.build all`.")
    film_cat = pd.read_pickle(config.CATALOG_PATH)
    film_emb = np.load(config.EMB_PATH)
    z = np.load(config.STYLE_PATH, allow_pickle=True)
    film_style = {k: z[k] for k in ("S", "measured", "tags", "keywords")}
    measured = film_style["measured"].astype(bool)
    if not args.synthetic:
        tmdb_tv.fetch_movie_reviews([int(t) for t in film_cat.tmdb_id[measured].dropna()])
    film_reviews = [tmdb_tv.movie_reviews(t) if m else [] for t, m in zip(film_cat.tmdb_id, measured)]

    embedder = load_embedder()
    models, report = style.train(film_cat, film_emb, film_style, film_reviews, embedder)
    cat = pd.read_pickle(paths.CATALOG_PATH)
    emb = np.load(paths.EMB_PATH)
    S = style.predict(models, emb, list(cat.genres), list(cat.keywords), list(cat.reviews), embedder)
    style.save(paths.STYLE_PATH, S, models)
    report["series"] = len(cat)
    report["series_with_reviews"] = int((cat.reviews.map(len) > 0).sum())
    print(f"Style des séries : appris sur {report['films_measured']} films du Tag Genome "
          f"({report['films_with_reviews']} avec des avis).")
    print(f"Qualité (corrélation avec le vrai profil, films mis de côté) : contenu seul "
          f"{report.get('content_corr_same_films', report['content_corr'])}, "
          f"contenu + avis {report.get('reviews_corr', '-')}")
    _write_metrics({"style": report})


def step_links(args) -> None:
    from . import links, trakt

    cat = pd.read_pickle(paths.CATALOG_PATH)
    trakt.fetch_related(list(zip(cat.tmdb_id.astype(int), cat.imdb_id)))
    index = {int(t): i for i, t in enumerate(cat.tmdb_id)}
    trakt_lists = [trakt.cached_related(t) for t in cat.tmdb_id]
    L = links.build(len(cat), index, trakt_lists, list(cat.recommendations))
    links.save(paths.LINKS_PATH, L)
    linked = np.asarray(L.getnnz(axis=1)) > 0
    rep = {"series": len(cat), "with_trakt": int(sum(x is not None and len(x) > 0 for x in trakt_lists)),
           "linked": int(linked.sum()), "links": int(L.nnz)}
    print(f"Séries liées : {rep['with_trakt']} séries avec Trakt, {rep['linked']} reliées à au moins une "
          f"autre, {rep['links']} liens.")
    _write_metrics({"links": rep})


def _write_metrics(update: dict) -> None:
    m = json.loads(paths.METRICS_PATH.read_text(encoding="utf-8")) if paths.METRICS_PATH.exists() else {}
    m.update(update)
    paths.METRICS_PATH.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["all", *STEPS])
    p.add_argument("--n", type=int, default=5000, help="nombre de séries au catalogue (les plus votées)")
    p.add_argument("--synthetic", action="store_true", help="tests : pas de téléchargement d'avis")
    args = p.parse_args(argv)
    for s in STEPS if args.step == "all" else [args.step]:
        t0 = time.time()
        print(f"\n=== séries : {s} ===")
        globals()[f"step_{s}"](args)
        print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
