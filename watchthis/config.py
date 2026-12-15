"""Shared paths and settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Windows without symlinks: silence a useless Hugging Face warning.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Local secrets (TMDB_API_KEY…): uncommitted .env file at the project root.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # no python-dotenv: environment variables only
    pass
DATA_DIR = Path(os.environ.get("WATCHTHIS_DATA", ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"          # extracted MovieLens archives
TMDB_CACHE = DATA_DIR / "tmdb"      # one JSON response per movie
MODEL_DIR = DATA_DIR / "model"      # ready-to-serve artefacts

CATALOG_PATH = MODEL_DIR / "catalog.pkl"
RATINGS_PATH = MODEL_DIR / "ratings.pkl"
EMB_PATH = MODEL_DIR / "embeddings.npy"
EMB_META = MODEL_DIR / "embedder.pkl"
ALS_PATH = MODEL_DIR / "als.npz"
STYLE_PATH = MODEL_DIR / "style.npz"             # style vectors (Tag Genome)
METRICS_PATH = MODEL_DIR / "metrics.json"

# Multilingual embedding model (synopses in French or English).
EMBED_MODEL = os.environ.get(
    "WATCHTHIS_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

CURRENT_YEAR = 2026
