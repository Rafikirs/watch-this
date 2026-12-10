from watchthis.data.movielens import parse_title


def test_parse_title():
    assert parse_title("Dinner Game, The (Dîner de cons, Le) (1998)") == ("The Dinner Game", ["Le Dîner de cons"], 1998.0)
    assert parse_title("Superbad (2007)") == ("Superbad", [], 2007.0)


def test_load_et_enrich(tmp_path, monkeypatch):
    import json

    import watchthis.data.tmdb as tmdb
    from watchthis.data.movielens import load_movielens

    (tmp_path / "movies.csv").write_text(
        'movieId,title,genres\n1,"Dinner Game, The (Dîner de cons, Le) (1998)",Comedy\n2,Superbad (2007),Comedy\n3,Rare (2001),Drama\n')
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n" + "".join(f"{u},{m},4.5,0\n" for u in range(1, 4) for m in (1, 2)) + "1,3,3.0,0\n")
    (tmp_path / "links.csv").write_text("movieId,imdbId,tmdbId\n1,0119038,9421\n2,0829482,8363\n3,1,1\n")
    (tmp_path / "tags.csv").write_text("userId,movieId,tag,timestamp\n1,1,quiproquo,0\n2,1,Quiproquo,0\n")
    cat, ratings = load_movielens(tmp_path, min_ratings=2)
    assert list(cat.title) == ["The Dinner Game", "Superbad"] and len(ratings) == 6
    assert cat.tags[0] == ["quiproquo"]

    cache = tmp_path / "tmdb"
    cache.mkdir()
    monkeypatch.setattr(tmdb, "TMDB_CACHE", cache)
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    raw = {"overview": "A dinner.", "runtime": 80, "original_language": "fr", "genres": [{"id": 35}],
           "credits": {"crew": [{"job": "Director", "department": "Directing", "name": "Francis Veber"}],
                       "cast": [{"name": "Jacques Villeret", "order": 0}]},
           "keywords": {"keywords": [{"name": "dinner"}]},
           "translations": {"translations": [{"iso_639_1": "fr", "data": {"title": "Le Dîner de cons", "overview": "Un dîner."}}]}}
    (cache / "9421.json").write_text(json.dumps(tmdb._slim(raw)))
    out = tmdb.enrich(cat)
    r = out.iloc[0]
    assert r.runtime == 80 and r.directors == ["Francis Veber"] and r.title_fr == "Le Dîner de cons"
    assert r.original_language == "fr" and r.enriched and not out.iloc[1].enriched
    assert out.iloc[1].directors == [] and out.iloc[1].runtime != out.iloc[1].runtime  # NaN
