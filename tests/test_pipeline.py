"""Bout en bout sur données synthétiques : build complet, sources, API."""
import importlib

import pytest


@pytest.fixture(scope="module")
def built(tmp_path_factory, ):
    import os

    d = tmp_path_factory.mktemp("data")
    os.environ["WATCHTHIS_DATA"] = str(d)
    os.environ["WATCHTHIS_RERANKER"] = "off"  # pas de téléchargement pendant les tests
    import watchthis.config as config
    importlib.reload(config)
    for mod in ["watchthis.recommender", "watchthis.embed", "watchthis.build", "watchthis.train_ranker", "watchthis.app"]:
        importlib.reload(importlib.import_module(mod))
    from watchthis.build import main

    main(["all", "--synthetic", "--queries", "600"])
    return config


def test_artefacts(built):
    for p in [built.CATALOG_PATH, built.EMB_PATH, built.ALS_PATH, built.GRAPH_PATH, built.KEYWORDS_PATH, built.RANKER_PATH, built.METRICS_PATH]:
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


def test_films_populaires_seulement_si_proches(built):
    """Un film seul, sans description ni ALS (film récent saisi via TMDB) : les films
    les mieux notés du catalogue n'entrent pas d'office dans les candidats."""
    import numpy as np

    from watchthis.query import parse
    from watchthis.recommender import P_SCOPE, Recommender

    rec = Recommender.load()
    for seed in np.flatnonzero(rec.cat.theme == 0)[:5]:
        cand = rec.candidates(parse(""), [int(seed)], None, use_collab=False)
        rang = np.expm1(np.minimum(cand.X.a_rank, cand.X.c_rank).to_numpy())
        assert (rang < P_SCOPE).all()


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


def _block(monkeypatch, *mods):
    """Simule Windows Smart App Control qui bloque des DLL."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *a, **k):
        if name.split(".")[0] in mods:
            raise ImportError("DLL load failed: bloqué")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", blocked)


@pytest.mark.parametrize("blocked,model,ranker", [
    (("implicit", "sklearn"), "LightGBM", "lightgbm"),
    (("implicit", "lightgbm"), "Gradient boosting (sklearn)", "sklearn"),
    (("implicit", "lightgbm", "sklearn"), "Régression logistique (numpy)", "numpy"),
])
def test_replis_dll_bloquees(built, monkeypatch, blocked, model, ranker):
    import json

    import numpy as np

    _block(monkeypatch, *blocked)
    from watchthis.build import main
    from watchthis.recommender import Recommender

    main(["als", "--synthetic"])
    assert np.abs(np.load(built.ALS_PATH)["item_factors"]).sum() > 0
    main(["ranker", "--synthetic", "--queries", "200"])
    report = json.loads(built.METRICS_PATH.read_text())
    assert report["model"] == model
    rec = Recommender.load()
    assert rec.ranker_name == ranker
    out = rec.recommend("un western", [1, 7], n=5)
    assert out["results"] and all("western" in r["genres"] for r in out["results"])
    m = report["metrics"]
    assert m[model]["ndcg@10"] >= m["Fusion RRF"]["ndcg@10"] * 0.8


FAKE_TMDB = {
    "title": "People We Meet on Vacation", "original_title": "People We Meet on Vacation",
    "release_date": "2026-01-09", "runtime": 117, "original_language": "en", "poster_path": "/p.jpg",
    "overview": "Un film romcom : mariage, rencontre, amour.", "overview_fr": "", "title_fr": "",
    "genre_ids": [35, 10749], "collection": "", "vote_count": 900, "vote_average": 7.1,
    "directors": ["Réalisateur Romcom 1"], "writers": [], "cast": ["Acteur romcom 3", "Acteur romcom 7"],
    "keywords": ["mariage", "amour"],
}


def test_film_hors_catalogue_via_tmdb(built, monkeypatch):
    """Un film absent du catalogue, trouvé sur TMDB, sert de graine (A et C, pas B)."""
    from fastapi.testclient import TestClient

    import watchthis.data.tmdb as tmdb
    from watchthis.app import app, engine
    from watchthis.build import main

    main(["ranker", "--synthetic", "--queries", "300"])  # LightGBM (les tests de repli l'ont remplacé)
    monkeypatch.setenv("TMDB_API_KEY", "test")
    monkeypatch.setattr(tmdb, "search", lambda q, limit=8: [
        {"id": 999001, "title": "Les Gens qu'on rencontre en vacances", "original_title": FAKE_TMDB["title"],
         "release_date": "2026-01-09", "poster_path": "/p.jpg", "popularity": 50}])
    monkeypatch.setattr(tmdb, "details", lambda tid: FAKE_TMDB)
    engine.cache_clear()
    client = TestClient(app)

    hits = client.get("/api/search", params={"q": "people we mee"}).json()
    assert hits and hits[-1]["external"] and hits[-1]["movie_id"] is None and hits[-1]["tmdb_id"] == 999001

    r = client.post("/api/recommend", json={"description": "", "movie_ids": [], "tmdb_ids": [999001]})
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert res and all(f["tmdb_id"] != 999001 for f in res)
    # le film ressemble aux comédies romantiques : elles doivent dominer
    assert sum({"comedie", "romance"} <= set(f["genres"]) for f in res[:10]) >= 5
    rec, _ = engine()
    i = rec.tmdb_to_idx[999001]
    assert rec._seed_only[i] and not rec.collab.known[i] and rec.graph.M.shape[0] == len(rec.cat)
    # deuxième appel : pas de nouvel ajout
    n = len(rec.cat)
    client.post("/api/recommend", json={"description": "drôle", "tmdb_ids": [999001]})
    assert len(rec.cat) == n


def test_catalog_row():
    from watchthis.data.tmdb import EXTRA_ID_OFFSET, catalog_row

    row = catalog_row(999001, FAKE_TMDB)
    assert row["movie_id"] == EXTRA_ID_OFFSET + 999001 and row["year"] == 2026
    assert row["genres"] == ["comedie", "romance"] and row["mean_rating"] == 3.55


def test_melange_connus_decouvertes():
    import numpy as np

    from watchthis.recommender import mix_known

    ranked = np.arange(40)
    known = np.ones(40, bool)
    known[[12, 20, 25, 33]] = False
    out = mix_known(ranked, known, 10)
    assert len(out) == len(set(out)) == 10
    assert (~known[out]).sum() == 3            # au moins 30 % de découvertes, pas plus que nécessaire
    assert list(out[:3]) == [0, 1, 2]         # l'ordre du classeur est respecté tant que les parts le sont
    # que des découvertes en tête : au moins la moitié de films connus s'il y en a
    known = np.zeros(40, bool)
    known[[15, 16, 30, 31, 32]] = True
    out = mix_known(ranked, known, 10)
    assert known[out].sum() == 5
    assert list(mix_known(np.arange(4), np.ones(4, bool), 10)) == [0, 1, 2, 3]


def test_metriques_honnetes(built):
    import json

    report = json.loads(built.METRICS_PATH.read_text())
    assert set(report["queries"]) == {"train", "val", "test"}
    assert 0 < report["candidate_recall"] <= 1
    m = report["metrics"]
    for k in ("Popularité seule", "Aléatoire (parmi les candidats)", "LightGBM"):
        assert k in m
    lo, hi = m["LightGBM"]["ndcg@10 IC95"]
    assert lo <= m["LightGBM"]["ndcg@10"] <= hi


def test_utilisateurs_disjoints():
    import numpy as np

    from watchthis.train_ranker import split_users

    parts = split_users(np.arange(1000))
    assert sum(len(p) for p in parts.values()) == 1000
    assert not set(parts["train"]) & set(parts["test"]) and not set(parts["val"]) & set(parts["test"])



def test_source_mots_cles(built):
    import numpy as np

    from watchthis.recommender import Recommender

    rec = Recommender.load()
    assert "maison hantée" in rec.keywords.match("un film de maison hantée")
    sk = rec.keywords.scores("maison hantée")
    top = np.argsort(-sk)[:20]
    assert all(rec.cat.theme[i] == 2 for i in top)  # thème horreur des données synthétiques
    out = rec.recommend("un film flippant de maison hantée", [], n=10)
    assert all("horreur" in r["genres"] for r in out["results"])
    assert any("K" in r["sources"] for r in out["results"])


def test_accents_conserves_pour_les_embeddings():
    from watchthis.query import parse

    assert parse("un drame émouvant, pas de film de guerre").semantic_text == "drame émouvant"
    assert "hantée" in parse("un film flippant de maison hantée").semantic_text
    c = parse("un drame sur l'après-guerre")
    assert not c.exclude and all("guerre" not in g for g in c.include)
    assert parse("pas de guerre, une comédie").exclude == [frozenset({"guerre"})]


def test_reclasseur(built, monkeypatch):
    """Le reclasseur réordonne les premiers résultats d'après la description."""
    import numpy as np

    from watchthis import rerank
    from watchthis.recommender import Recommender

    class Faux:
        model_name = "faux"

        def scores(self, query, docs):  # préfère les films dont la fiche parle de « fantôme »
            return np.array([float("fantôme" in d) for d in docs])

    rec = Recommender.load()
    assert rec.reranker is None
    import watchthis.recommender as R

    monkeypatch.setattr(rerank, "WEIGHT", 10.0)  # reclasseur prépondérant : on teste le mécanisme
    monkeypatch.setattr(R, "MIN_DISCOVERIES", 0.0)  # sans le mélange connus / découvertes
    monkeypatch.setattr(R, "MIN_KNOWN", 0.0)
    rec.reranker = Faux()
    out = rec.recommend("un film de maison hantée", [], n=10)
    assert out["reranker"] == "faux"
    fiches = [rerank.doc_text(rec.cat.iloc[rec.id_to_idx[r["movie_id"]]], {}) for r in out["results"][:3]]
    assert all("fantôme" in f for f in fiches)
    # sans description : le reclasseur n'intervient pas
    rec.reranker = None
    base = rec.recommend("", [1, 7], n=10)
    rec.reranker = Faux()
    assert [r["movie_id"] for r in rec.recommend("", [1, 7], n=10)["results"]] == [r["movie_id"] for r in base["results"]]


def test_rerank_garde_les_autres_derriere():
    import numpy as np

    from watchthis.rerank import rerank

    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    out = rerank(s, np.array([0.0, 0.0, 9.0]), np.array([0, 1, 2]))
    assert out[2] > out[1] and out[[0, 1, 2]].min() > out[[3, 4]].max()
