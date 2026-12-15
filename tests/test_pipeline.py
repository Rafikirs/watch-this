"""End to end on synthetic data: full build, style, collaborative, API."""
import importlib

import numpy as np
import pytest


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("data")
    os.environ["WATCHTHIS_DATA"] = str(d)
    import watchthis.config as config
    importlib.reload(config)
    for mod in ["watchthis.recommender", "watchthis.embed", "watchthis.evaluate", "watchthis.build", "watchthis.app"]:
        importlib.reload(importlib.import_module(mod))
    from watchthis.build import main

    main(["all", "--synthetic"])
    return config


def _theme_ids(rec, theme, k=2):
    return [int(m) for m in rec.cat[rec.cat.theme == theme].movie_id[:k]]


def test_artefacts(built):
    for p in [built.CATALOG_PATH, built.EMB_PATH, built.ALS_PATH, built.STYLE_PATH, built.METRICS_PATH]:
        assert p.exists(), p


def test_style_measured_and_estimated(built):
    import json

    from watchthis.sources.style import Style

    st = Style.load(built.STYLE_PATH)
    report = json.loads(built.METRICS_PATH.read_text(encoding="utf-8"))["style"]
    assert report["person_tags_removed"] == 1                 # the director's name is removed
    assert not any(t.startswith("director") for t in st.tags)
    assert 0 < st.measured.mean() < 1                          # some are estimated
    assert report["content_corr"] > 0.5
    # an estimated movie mostly looks like the movies of its theme
    from watchthis.recommender import Recommender

    rec = Recommender.load()
    i = int(np.flatnonzero(~st.measured)[0])
    sim = st.similarity(i)
    top = np.argsort(-sim)[1:11]
    assert (rec.cat.theme.to_numpy()[top] == rec.cat.theme[i]).mean() >= 0.8


def test_recommendations_in_the_same_style(built):
    from watchthis.recommender import MIN_STYLE, Recommender

    rec = Recommender.load()
    seeds = _theme_ids(rec, 6)  # westerns
    out = rec.recommend(seeds, n=15)
    res = out["results"]
    assert len(res) == 15
    assert all(r["movie_id"] not in seeds for r in res)
    assert sum("western" in r["genres"] for r in res) >= 14
    assert all(r["because"] for r in res)
    # nothing below the style threshold
    idx, _, seed_of = rec.rank([rec.id_to_idx[s] for s in seeds])
    sims = np.array([rec.style.similarity(int(s))[int(i)] for i, s in zip(idx, seed_of)])
    assert (sims >= MIN_STYLE).all()


def test_several_seeds_all_represented(built):
    from watchthis.recommender import Recommender

    rec = Recommender.load()
    seeds = _theme_ids(rec, 6, 1) + _theme_ids(rec, 2, 1)  # a western and a horror movie
    res = rec.recommend(seeds, n=12)["results"]
    themes = {g for r in res for g in r["genres"]}
    assert "western" in themes and "horror" in themes
    becauses = {r["because"] for r in res}
    assert len(becauses) == 2


def test_people_low_weight(built):
    """Same director but a different style: never recommended."""
    from watchthis.recommender import Recommender

    rec = Recommender.load()
    seed = rec.id_to_idx[_theme_ids(rec, 6, 1)[0]]
    director = next(iter(rec._directors[seed]))
    rec._directors[0] = {director}  # a movie of another theme, same director
    idx, _, _ = rec.rank([seed])
    if rec.cat.theme[0] != 6:
        assert 0 not in set(idx.tolist())


def test_automatic_evaluation(built):
    import json

    ev = json.loads(built.METRICS_PATH.read_text(encoding="utf-8"))["eval"]
    v = ev["variants"]
    site = v["Style + collaborative (site)"]
    assert ev["n_queries"] > 20
    assert site["off_topic"] == 0.0
    assert site["style"] > v["Popularity only"]["style"]
    assert site["recall"] > v["Popularity only"]["recall"]


def test_api(built):
    from fastapi.testclient import TestClient

    from watchthis.app import app, engine

    engine.cache_clear()
    client = TestClient(app)
    assert client.get("/").status_code == 200
    hits = client.get("/api/search", params={"q": "western no. 7"}).json()
    assert hits and hits[0]["title"].startswith("Western")
    r = client.post("/api/recommend", json={"movie_ids": [hits[0]["movie_id"]]})
    assert r.status_code == 200
    assert sum("western" in f["genres"] for f in r.json()["results"]) >= 20
    assert client.post("/api/recommend", json={"movie_ids": []}).status_code == 400
    assert client.get("/api/status").json()["collaborative"]


def _block(monkeypatch, *mods):
    """Simulate Windows Smart App Control blocking DLLs."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *a, **k):
        if name.split(".")[0] in mods:
            raise ImportError("DLL load failed: blocked")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", blocked)


def test_numpy_als_fallback(built, monkeypatch):
    _block(monkeypatch, "implicit", "sklearn")
    from watchthis.build import main
    from watchthis.recommender import Recommender

    main(["als", "--synthetic"])
    assert np.abs(np.load(built.ALS_PATH)["item_factors"]).sum() > 0
    main(["style", "--synthetic"])
    rec = Recommender.load()
    res = rec.recommend(_theme_ids(rec, 6), n=5)["results"]
    assert res and all("western" in r["genres"] for r in res)


FAKE_TMDB = {
    "title": "People We Meet on Vacation", "original_title": "People We Meet on Vacation",
    "release_date": "2026-01-09", "runtime": 117, "original_language": "en", "poster_path": "/p.jpg",
    "overview": "A romcom movie: wedding, meeting, love.", "overview_fr": "", "title_fr": "",
    "genre_ids": [35, 10749], "collection": "", "vote_count": 900, "vote_average": 7.1,
    "directors": ["Director Romcom 1"], "writers": [], "cast": ["Actor romcom 3", "Actor romcom 7"],
    "keywords": ["wedding", "love"],
}


def test_movie_outside_catalog_via_tmdb(built, monkeypatch):
    """A movie missing from the catalog, found on TMDB: estimated style, relay seeds for the collaborative part."""
    from fastapi.testclient import TestClient

    import watchthis.data.tmdb as tmdb
    from watchthis.app import app, engine

    monkeypatch.setenv("TMDB_API_KEY", "test")
    monkeypatch.setattr(tmdb, "search", lambda q, limit=8: [
        {"id": 999001, "title": "People We Meet on Vacation", "original_title": FAKE_TMDB["title"],
         "release_date": "2026-01-09", "poster_path": "/p.jpg", "popularity": 50}])
    monkeypatch.setattr(tmdb, "details", lambda tid: FAKE_TMDB)
    engine.cache_clear()
    client = TestClient(app)

    hits = client.get("/api/search", params={"q": "people we mee"}).json()
    assert hits and hits[-1]["external"] and hits[-1]["movie_id"] is None and hits[-1]["tmdb_id"] == 999001

    r = client.post("/api/recommend", json={"movie_ids": [], "tmdb_ids": [999001]})
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert res and all(f["tmdb_id"] != 999001 for f in res)
    assert sum({"comedy", "romance"} <= set(f["genres"]) for f in res[:10]) >= 8
    rec, _ = engine()
    i = rec.tmdb_to_idx[999001]
    assert rec._seed_only[i] and not rec.collab.known[i]
    assert rec.style.S.shape[0] == len(rec.cat) and not rec.style.measured[i]
    assert rec.collab_scores(i) is not None  # relay seeds
    n = len(rec.cat)
    client.post("/api/recommend", json={"tmdb_ids": [999001]})
    assert len(rec.cat) == n


def test_catalog_row():
    from watchthis.data.tmdb import EXTRA_ID_OFFSET, catalog_row

    row = catalog_row(999001, FAKE_TMDB)
    assert row["movie_id"] == EXTRA_ID_OFFSET + 999001 and row["year"] == 2026
    assert row["genres"] == ["comedy", "romance"] and row["mean_rating"] == 3.55


def test_known_discovery_mix():
    from watchthis.recommender import mix_known

    ranked = np.arange(40)
    known = np.ones(40, bool)
    known[[12, 20, 25, 33]] = False
    out = mix_known(ranked, known, 10)
    assert len(out) == len(set(out)) == 10
    assert (~known[out]).sum() == 3            # at least 30% discoveries, no more than needed
    assert list(out[:3]) == [0, 1, 2]         # the order is kept as long as the shares are
    known = np.zeros(40, bool)
    known[[15, 16, 30, 31, 32]] = True
    out = mix_known(ranked, known, 10)
    assert known[out].sum() == 5
    assert list(mix_known(np.arange(4), np.ones(4, bool), 10)) == [0, 1, 2, 3]


def test_alignment_by_imdb():
    import pandas as pd

    from watchthis.sources.style import align

    cat = pd.DataFrame({"movie_id": [1, 2, 10000123], "imdb_id": ["tt0114709", "", "0000123"],
                        "source": ["movielens", "movielens", "tmdb"]})
    wide = pd.DataFrame({"a": [0.1, 0.2, 0.3]}, index=[1, 2, 77])
    rows = align(cat, wide, {1: 114709, 2: 999, 77: 123})
    assert list(rows) == [0, 1, 2]


def test_legacy_genre_keys():
    """Catalogs built before the English genre keys are converted when loaded."""
    from watchthis.text import english_genres

    assert english_genres(["comedie", "sf", "western"]) == ["comedy", "scifi", "western"]
    assert english_genres(["comedy"]) == ["comedy"]
