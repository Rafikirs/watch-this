"""Small text helpers (accent-free normalisation) and genre keys."""
from __future__ import annotations

import re
import unicodedata

GENRE_LABELS = {
    "action": "Action", "adventure": "Adventure", "animation": "Animation", "family": "Family",
    "comedy": "Comedy", "crime": "Crime", "documentary": "Documentary", "drama": "Drama",
    "fantasy": "Fantasy", "film-noir": "Film noir", "history": "History", "horror": "Horror",
    "musical": "Musical", "mystery": "Mystery", "romance": "Romance", "scifi": "Science fiction",
    "thriller": "Thriller", "war": "War", "western": "Western",
}

# Genre keys used before the code was translated to English. Catalogs built before then
# still contain them: `english_genres` converts them when a catalog is loaded.
LEGACY_GENRES = {
    "aventure": "adventure", "famille": "family", "comedie": "comedy", "documentaire": "documentary",
    "drame": "drama", "fantastique": "fantasy", "histoire": "history", "horreur": "horror",
    "mystere": "mystery", "sf": "scifi", "guerre": "war",
}


def english_genres(genres) -> list[str]:
    return sorted({LEGACY_GENRES.get(g, g) for g in genres})


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm(s: str) -> str:
    """Lower case, no accents, punctuation -> spaces, single spaces."""
    s = strip_accents(s.lower()).replace("’", "'")
    s = re.sub(r"[^a-z0-9']+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
