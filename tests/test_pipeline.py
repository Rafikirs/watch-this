"""Bout en bout sur données synthétiques : build complet, sources, API."""
import importlib

import pytest


@pytest.fixture(scope="module")
def built(tmp_path_factory, ):
    import os

    d = tmp_path_factory.mktemp("data")
    os.environ["WATCHTHIS_DATA"] = str(d)
    import watchthis.config as config
    importlib.reload(config)
    for mod in ["watchthis.recommender", "watchthis.embed", "watchthis.build", "watchthis.train_ranker", "watchthis.app"]:
        importlib.reload(importlib.import_module(mod))
    from watchthis.build import main

    main(["all", "--synthetic", "--queries", "200"])
    return config


def test_artefacts(built):
    for p in [built.CATALOG_PATH, built.EMB_PATH, built.ALS_PATH, built.GRAPH_PATH, built.RANKER_PATH, built.METRICS_PATH]:
        assert p.exists(), p


def test_recommandation_respecte_les_filtres(built):
    from watchthis.recommender import Recommender

    rec = Recommender.load()
    seeds = [int(m) for m in rec.cat[rec.cat.theme == 0].movie_id[:2]]
    out = rec.recommend("un film court et drôle, pas de comédie romantique", seeds, n=15)
    assert out["ranker"] == "lightgbm" and out["results"]
    for r in out["results"]:
        assert r["movie_id"] not in seeds
        assert not {"comedie", "romance"} <= set(r["genres"])
        assert r["runtime"] is None or r["runtime"] <= 100
    # le thème des films saisis domine
    top = [r for r in out["results"][:10] if "comedie" in r["genres"]]
    assert len(top) >= 7


def test_chaque_source_produit_des_candidats(built):
    from watchthis.query import parse
    from watchthis.recommender import Recommender

    rec = Recommender.load()
    c = parse("espace astronaute")
    cand = rec.candidates(c, [3, 11], rec.encode_query(c))
    for k in "ABC":
        assert cand.in_source[k].any(), k


def test_api(built):
    from fastapi.testclient import TestClient

    from watchthis.app import app, engine

    engine.cache_clear()
    client = TestClient(app)
    assert client.get("/").status_code == 200
    hits = client.get("/api/search", params={"q": "western n°7"}).json()
    assert hits and hits[0]["title"].startswith("Western")
    r = client.post("/api/recommend", json={"description": "un western", "movie_ids": []})
    assert r.status_code == 200
    assert all("western" in f["genres"] for f in r.json()["results"])
    assert client.post("/api/recommend", json={"description": "", "movie_ids": []}).status_code == 400


def test_replis_sans_implicit_ni_lightgbm(built, monkeypatch):
    """Simule Windows Smart App Control qui bloque les DLL d'implicit et de LightGBM."""
    import builtins
    import json

    import numpy as np

    real_import = builtins.__import__

    def blocked(name, *a, **k):
        if name.split(".")[0] in ("implicit", "lightgbm"):
            raise ImportError("DLL load failed: bloqué")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", blocked)
    from watchthis.build import main
    from watchthis.recommender import Recommender

    main(["als", "--synthetic"])
    assert np.abs(np.load(built.ALS_PATH)["item_factors"]).sum() > 0
    main(["ranker", "--synthetic", "--queries", "200"])
    assert built.RANKER_FALLBACK_PATH.exists() and not built.RANKER_PATH.exists()
    report = json.loads(built.METRICS_PATH.read_text())
    assert report["model"].startswith("Gradient boosting")
    rec = Recommender.load()
    assert rec.ranker_name == "sklearn"
    out = rec.recommend("un western", [], n=5)
    assert out["results"] and all("western" in r["genres"] for r in out["results"])
