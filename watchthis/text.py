"""Petits utilitaires texte (normalisation sans accents, etc.)."""
from __future__ import annotations

import re
import unicodedata

GENRE_LABELS = {
    "action": "Action", "aventure": "Aventure", "animation": "Animation", "famille": "Famille",
    "comedie": "Comédie", "crime": "Policier", "documentaire": "Documentaire", "drame": "Drame",
    "fantastique": "Fantastique", "film-noir": "Film noir", "histoire": "Historique",
    "horreur": "Horreur", "musical": "Musical", "mystere": "Mystère", "romance": "Romance",
    "sf": "Science-fiction", "thriller": "Thriller", "guerre": "Guerre", "western": "Western",
}

LANG_LABELS = {
    "fr": "français", "en": "anglais", "ko": "coréen", "ja": "japonais", "it": "italien",
    "es": "espagnol", "de": "allemand", "zh": "chinois", "cn": "chinois", "hi": "indien",
    "sv": "suédois", "da": "danois", "no": "norvégien", "ru": "russe", "pt": "portugais",
    "fa": "iranien", "tr": "turc", "pl": "polonais", "th": "thaïlandais",
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm(s: str) -> str:
    """minuscules, sans accents, ponctuation -> espaces, espaces simples."""
    s = strip_accents(s.lower()).replace("’", "'")
    s = re.sub(r"[^a-z0-9']+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
