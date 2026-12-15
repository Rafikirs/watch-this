"""Emplacements des données du mode séries (sous data/, à côté de celles des films)."""
from __future__ import annotations

from .. import config

SERIES_DIR = config.DATA_DIR / "series"            # artefacts prêts à servir
TV_CACHE = config.DATA_DIR / "tmdb_tv"              # une réponse TMDB par série
MOVIE_REVIEWS_CACHE = config.DATA_DIR / "tmdb_reviews"  # avis TMDB des films (apprentissage du style)
TRAKT_CACHE = config.DATA_DIR / "trakt"             # séries liées selon Trakt

CATALOG_PATH = SERIES_DIR / "catalog.pkl"
EMB_PATH = SERIES_DIR / "embeddings.npy"
STYLE_PATH = SERIES_DIR / "style.npz"
LINKS_PATH = SERIES_DIR / "links.npz"
METRICS_PATH = SERIES_DIR / "metrics.json"
