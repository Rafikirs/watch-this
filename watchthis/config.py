"""Chemins et réglages partagés."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Windows sans liens symboliques : avertissement Hugging Face inutile.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Secrets locaux (TMDB_API_KEY…) : fichier .env non versionné à la racine du projet.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # python-dotenv absent : on se contente des variables d'environnement
    pass
DATA_DIR = Path(os.environ.get("WATCHTHIS_DATA", ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"          # archives MovieLens extraites
TMDB_CACHE = DATA_DIR / "tmdb"      # une réponse JSON par film
MODEL_DIR = DATA_DIR / "model"      # artefacts prêts à servir

CATALOG_PATH = MODEL_DIR / "catalog.pkl"
RATINGS_PATH = MODEL_DIR / "ratings.pkl"
EMB_PATH = MODEL_DIR / "embeddings.npy"
EMB_META = MODEL_DIR / "embedder.pkl"
ALS_PATH = MODEL_DIR / "als.npz"
GRAPH_PATH = MODEL_DIR / "graph.npz"
GRAPH_META = MODEL_DIR / "graph_entities.pkl"
KEYWORDS_PATH = MODEL_DIR / "keywords.pkl"        # source K (mots-clés)
RANKER_PATH = MODEL_DIR / "ranker.txt"            # LightGBM
RANKER_FALLBACK_PATH = MODEL_DIR / "ranker.pkl"   # repli scikit-learn
METRICS_PATH = MODEL_DIR / "metrics.json"

# Modèle d'embeddings multilingue (les descriptions sont en français, les synopsis en anglais).
EMBED_MODEL = os.environ.get(
    "WATCHTHIS_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

CURRENT_YEAR = 2026
