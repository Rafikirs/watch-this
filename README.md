# watch-this

A small **local** movie recommendation site. Enter movies you liked (a new box
appears after each one), and the site suggests movies **in the same style** that
people who liked your movies also liked. A **Movies / TV shows** toggle at the top
of the page switches to TV shows, which work the same way (see
[watchthis/series/README.md](watchthis/series/README.md)).

No LLM, no paid service: everything runs on your machine.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Optional but strongly recommended: free key at https://www.themoviedb.org/settings/api
cp .env.example .env           # then paste your key into .env (this file is never committed)

python -m watchthis.build all  # downloads MovieLens and the Tag Genome, enriches, computes everything
python -m watchthis.app        # → http://127.0.0.1:8000 (movies and TV shows)
```

Useful options:

| Command | Effect |
| --- | --- |
| `build all --dataset small` | MovieLens "latest-small" (~9,000 movies, 100,000 ratings): a few minutes, but weaker ALS |
| `build all` (default `32m`) | MovieLens 32M, movies with at least 50 ratings (~16,000 movies). Allow ~15–30 min the first time |
| `build all --min-ratings 20` | larger catalog |
| `build all --tmdb-extra 5000` | number of recent TMDB movies added to the catalog (default 3000, `0` for none) |
| `build all --synthetic` | made-up data, to try the site without network |
| `build style` | run a single step (`catalog`, `embed`, `als`, `style`, `eval`) |

The TMDB key is read from the `.env` file at the project root (or from the
`TMDB_API_KEY` environment variable, which takes precedence). Never put it in a file
tracked by git.

Everything is written to `data/` (ignored by git). TMDB responses are cached: running
again only downloads what is missing.

**Recent movies and movies outside the catalog.** MovieLens stops at its release
date (2018 for `small`, end of 2023 for `32m`). With a TMDB key, the build adds the
most voted TMDB movies released since then (`--tmdb-extra` option). In the "liked
movie" boxes, the search also queries TMDB: **any movie** can be entered. If it is
not in the catalog, it is added on the fly.

**Without a TMDB key**, the site runs in degraded mode: no synopses, posters or
cast, and the style of movies the Tag Genome does not cover is estimated less well.

## How it works

Two ideas: **style** (does this movie look like the one you liked?) and
**collaborative filtering** (did people who liked your movie like this one?). Style
decides what can be recommended; collaborative filtering ranks.

**Style vectors (`sources/style.py`).** The MovieLens
[Tag Genome 2021](https://grouplens.org/datasets/movielens/tag-genome-2021/) scores
about 9,700 movies from 0 to 1 on 1,084 tags ("feel-good", "atmospheric", "dark",
"quirky", "twist ending"…). Every movie becomes a style vector; two movies are alike
when their centred vectors are close (cosine). Tags that are people's names
("tom hanks") or judgements ("masterpiece", "70mm", "oscar…") are removed. For
movies the genome does not cover, the vector is estimated by ridge regression from
the synopsis embedding, genres, TMDB keywords and, when the movie has MovieLens
ratings, its ALS factors. An estimated vector counts a bit less (× 0.9) than a
measured one.

**Collaborative filtering (`sources/collaborative.py`).** Implicit ALS on MovieLens
ratings ≥ 3.5. A liked movie becomes a one-movie "user" (fold-in); its scores are
damped by the vector norms so that heavily rated movies are not always favoured. A
liked movie without MovieLens ratings goes through its 5 closest style neighbours
that do have some ("relay seeds").

**Putting it together (`recommender.py`), for each liked movie:**

1. *Style filter*: the 200 closest movies in style, with a cosine of at least 0.15.
   A movie that looks like none of your movies cannot come out.
2. *Score* (percentiles among the kept movies): 45% collaborative, 40% style,
   10% mean rating, 5% same director / writer / actors, minus an era penalty beyond
   a 10-year gap.
3. *Several liked movies*: each recommendation keeps the score of the seed that
   suits it best, plus a bonus when other seeds kept it too; seeds then take turns
   so that each one is represented.
4. *Known and discoveries*: at least 50% known movies (the catalog's 10% most rated)
   and at least 30% discoveries, marked with a badge.

Each result shows the liked movie that brought it and the style tags they share.
The weights are constants at the top of `recommender.py`.

## Measuring quality

`python -m watchthis.build eval` takes held-out MovieLens users (never seen by ALS),
uses 1 to 3 of their liked movies as seeds and measures, on the 24 recommended
movies: recall (share of their other liked movies found), the mean style similarity
with the closest seed, the share of off-topic movies (below the style threshold) and
the share of discoveries. Baselines: collaborative only, style only, popularity only.
Results go to `data/model/metrics.json`. Recall rewards what people also liked, not
similarity: collaborative filtering alone can have a better recall while suggesting
unrelated movies.

## Layout

```
watchthis/
  build.py            # build CLI
  app.py              # FastAPI server + API (/api/search, /api/recommend)
  recommender.py      # style filter, ranking, known/discoveries
  evaluate.py         # evaluation on held-out users
  embed.py search.py text.py synthetic.py
  data/movielens.py data/tmdb.py data/genome.py
  sources/style.py sources/collaborative.py
  static/             # single page (HTML/CSS/JS, no framework)
  series/             # TV show mode (separate, see its README)
tests/                # pytest, on synthetic data
```

`pytest` runs the suite (≈ 5 s, no network).

Data: [MovieLens](https://grouplens.org/datasets/movielens/) (GroupLens) and
[TMDB](https://www.themoviedb.org). This product uses the TMDB API but is not
endorsed or certified by TMDB.
