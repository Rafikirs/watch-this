"""Mode séries, sur données synthétiques (sans réseau) : build complet et API."""
import importlib
import json

import numpy as np
import pytest

from watchthis.synthetic import STYLE_TAGS, THEMES

# thème synthétique -> genres TMDB des séries
TV_THEMES = {0: [35], 3: [10765, 18], 4: [80], 6: [37]}


def _fake_series(n_per_theme=30):
    rng = np.random.default_rng(1)
    out = {}
    for t, gids in TV_THEMES.items():
        name, _, kws, lang = THEMES[t]
        ids = [500000 + 1000 * t + k for k in range(n_per_theme)]
        for k, tid in enumerate(ids):
            style = ", ".join(rng.choice(STYLE_TAGS[t], size=2, replace=False))
            out[tid] = {
                "name": f"Série {name} {k}", "original_name": "", "name_fr": "",
                "overview": f"Une série {name} : {', '.join(rng.choice(kws, size=3, replace=False))}.",
                "overview_fr": "", "first_air_date": f"{2000 + k % 20}-01-01", "last_air_date": "2024-01-01",
                "status": "Ended", "n_seasons": 3, "episode_runtime": 45, "genre_ids": gids,
                "created_by": [f"Créateur {name} {k % 4}"], "networks": ["HBO"], "cast": [f"Acteur {name} {k % 9}"],
                "keywords": list(rng.choice(kws, size=3, replace=False)), "original_language": lang,
                "origin_country": ["US"], "poster_path": "", "vote_count": int(1000 / (k + 1)) + 50,
                "vote_average": 7.0 + (k % 5) / 5, "imdb_id": f"tt{tid}",
                "recommendations": [int(x) for x in rng.choice(ids, size=6, replace=False) if x != tid],
                "similar": [], "reviews": [f"A {style} show. Really {style}."] if k % 3 else [],
            }
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("data")
    os.environ["WATCHTHIS_DATA"] = str(d)
    import watchthis.config as config
    importlib.reload(config)
    for mod in ["watchthis.recommender", "watchthis.embed", "watchthis.evaluate", "watchthis.build", "watchthis.app",
                "watchthis.series.paths", "watchthis.series.tmdb_tv", "watchthis.series.trakt",
                "watchthis.series.recommender", "watchthis.series.build", "watchthis.series.app"]:
        importlib.reload(importlib.import_module(mod))
    from watchthis.build import main as film_build

    film_build(["all", "--synthetic"])

    from watchthis.series import paths, tmdb_tv
    import pandas as pd

    # avis de films : leurs étiquettes de style apparaissent dans le texte
    cat = pd.read_pickle(config.CATALOG_PATH)
    paths.MOVIE_REVIEWS_CACHE.mkdir(parents=True)
    for r in cat.itertuples():
        txt = f"So {' and '.join(STYLE_TAGS[r.theme])}. Loved how {STYLE_TAGS[r.theme][0]} it was."
        (paths.MOVIE_REVIEWS_CACHE / f"{int(r.tmdb_id)}.json").write_text(json.dumps({"reviews": [txt]}))
    series = _fake_series()
    paths.TV_CACHE.mkdir(parents=True)
    for tid, dd in series.items():
        (paths.TV_CACHE / f"{tid}.json").write_text(json.dumps(dd))
    tmdb_tv.discover = lambda n, min_votes=100: list(series)[:n]
    os.environ.pop("TRAKT_CLIENT_ID", None)

    from watchthis.series.build import main

    main(["all", "--synthetic"])
    return paths


def test_artefacts_series(built):
    for p in [built.CATALOG_PATH, built.EMB_PATH, built.STYLE_PATH, built.LINKS_PATH, built.METRICS_PATH]:
        assert p.exists(), p
    m = json.loads(built.METRICS_PATH.read_text(encoding="utf-8"))
    assert m["style"]["films_with_reviews"] > 200 and m["style"]["reviews_corr"] > 0.5
    assert m["links"]["linked"] == m["links"]["series"] == 120


def test_series_du_meme_style(built):
    from watchthis.series.recommender import SeriesRecommender

    rec = SeriesRecommender.load()
    sf = [503000, 503001]  # thème 3 = sf ; 506000 = western
    res = rec.recommend([506000, 506001], n=12)["results"]
    assert len(res) == 12
    assert sum("western" in r["genres"] for r in res) >= 11
    assert all(r["tmdb_id"] not in (506000, 506001) for r in res)
    res = rec.recommend(sf, n=10)["results"]
    assert sum("sf" in r["genres"] for r in res) >= 9


def test_deux_series_differentes(built):
    from watchthis.series.recommender import SeriesRecommender

    rec = SeriesRecommender.load()
    res = rec.recommend([500000, 506000], n=10)["results"]
    g = [set(r["genres"]) for r in res]
    assert sum("western" in x for x in g) >= 3 and sum("comedie" in x for x in g) >= 3
    assert len({r["because"] for r in res}) == 2


def test_style_lu_par_la_classe_des_films(built):
    from watchthis.sources.style import Style

    st = Style.load(built.STYLE_PATH)
    assert st.S.shape[0] == 120 and not st.measured.any()


def test_api_series_et_films(built, monkeypatch):
    from fastapi.testclient import TestClient

    from watchthis.series import app as series_app
    from watchthis.series import tmdb_tv

    series_app.engine.cache_clear()
    monkeypatch.setenv("TMDB_API_KEY", "test")
    monkeypatch.setattr(tmdb_tv, "search", lambda q, limit=8: [])
    client = TestClient(series_app.app)
    assert client.get("/series").status_code == 200
    assert client.get("/").status_code == 200                     # le site des films est toujours là
    hits = client.get("/api/series/search", params={"q": "série western 3"}).json()
    assert hits and hits[0]["title"] == "Série western 3"
    r = client.post("/api/series/recommend", json={"tmdb_ids": [hits[0]["tmdb_id"]]})
    assert r.status_code == 200 and r.json()["results"]
    assert client.post("/api/series/recommend", json={"tmdb_ids": []}).status_code == 400


def test_serie_hors_catalogue(built, monkeypatch):
    from watchthis.series import tmdb_tv
    from watchthis.series.recommender import SeriesRecommender

    rec = SeriesRecommender.load()
    extra = dict(_fake_series()[506004], name="Nouveau western", reviews=[])
    monkeypatch.setattr(tmdb_tv, "details", lambda tid: extra)
    res = rec.recommend([999999], n=8)["results"]
    assert res and sum("western" in r["genres"] for r in res) >= 7
    assert rec._seed_only[rec.tmdb_to_idx[999999]]
