# TV show mode

Same principle as for movies, for TV shows: enter shows you liked, and the site
suggests shows (and only shows).

TV shows are on the same page as movies: a **Movies / TV shows** toggle at the top
switches between them, and each side keeps its own entries and results.

The TV show engine lives in this folder (plus `tests/test_series.py`). The movie site
only plugs in its API when the folder exists: to roll back, delete both, and the
toggle disappears.

## Getting started

The movie mode must be built first (`python -m watchthis.build all`): the style of
TV shows is learnt on the Tag Genome movies.

In `.env`, next to the TMDB key (required here), a free Trakt key (optional but
recommended): create an app on https://trakt.tv/oauth/applications/new (redirect
uri `urn:ietf:wg:oauth:2.0:oob`) and copy its Client ID:

```
TRAKT_CLIENT_ID=...
```

```
python -m watchthis.series.build all   # ~40 min the first time (Trakt is slow), everything is cached
python -m watchthis.app                # http://127.0.0.1:8000, then the TV shows toggle
```

`--n 3000` for a smaller catalog (default: the 5,000 most voted shows on TMDB,
without reality TV, talk shows, news and soaps).

## How it works

**Style.** There is no Tag Genome for TV shows. On the movies it covers, we learn to
predict tag scores ("dark", "funny", "slow paced"…) from what we know about a
title: synopsis, genres, TMDB keywords, and above all its TMDB reviews (their
embedding, and how often each tag appears in their text). These models are then
applied to the shows. The quality (correlation with the true profile on held-out
movies) is printed by the build.

**"Collaborative".** There is no large public dataset of TV show ratings: we use
Trakt's related shows (computed from what its users watch) and TMDB
recommendations, as a graph (direct links, plus a little of the two-step links).

**Ranking.** For each liked show: the 150 closest shows in style (cosine ≥ 0.15),
scored 45% links, 40% style, 10% mean rating, 5% same creators or actors, minus an
era penalty; liked shows take turns; at least 50% known shows and 30% discoveries.
Settings at the top of `recommender.py`.

## Files

```
tmdb_tv.py      TMDB shows (list, records, reviews) and movie reviews
trakt.py        Trakt related shows
style.py        style vectors learnt on the movie Tag Genome
links.py        graph of related shows
recommender.py  style filter, ranking
build.py        build (data/series, caches data/tmdb_tv, data/tmdb_reviews, data/trakt)
app.py          TV show API (/api/series/…), plugged into watchthis/app.py
```
