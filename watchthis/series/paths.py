"""Where the TV show data lives (under data/, next to the movie data)."""
from __future__ import annotations

from .. import config

SERIES_DIR = config.DATA_DIR / "series"            # ready-to-serve artefacts
TV_CACHE = config.DATA_DIR / "tmdb_tv"              # one TMDB response per show
MOVIE_REVIEWS_CACHE = config.DATA_DIR / "tmdb_reviews"  # TMDB movie reviews (to learn style)
TRAKT_CACHE = config.DATA_DIR / "trakt"             # related shows according to Trakt

CATALOG_PATH = SERIES_DIR / "catalog.pkl"
EMB_PATH = SERIES_DIR / "embeddings.npy"
STYLE_PATH = SERIES_DIR / "style.npz"
LINKS_PATH = SERIES_DIR / "links.npz"
METRICS_PATH = SERIES_DIR / "metrics.json"
