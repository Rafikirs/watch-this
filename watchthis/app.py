"""Serveur web local : `python -m watchthis.app` puis http://127.0.0.1:8000"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .recommender import Recommender, load_metrics
from .search import TitleIndex

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="watch-this")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache(maxsize=1)
def engine() -> tuple[Recommender, TitleIndex]:
    if not config.CATALOG_PATH.exists():
        raise HTTPException(503, "Modèles absents : lance d'abord `python -m watchthis.build all`.")
    rec = Recommender.load()
    return rec, TitleIndex(rec.cat)


class RecoRequest(BaseModel):
    description: str = Field("", max_length=1000)
    movie_ids: list[int] = Field(default_factory=list, max_length=30)
    n: int = Field(20, ge=1, le=60)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    rec, _ = engine()
    return {
        "movies": len(rec.cat),
        "enriched": rec.enriched,
        "sources": {"A": True, "B": rec.collab is not None, "C": rec.graph is not None},
        "ranker": "lightgbm" if rec.ranker is not None else "rrf",
        "metrics": load_metrics().get("metrics", {}),
    }


@app.get("/api/search")
def search(q: str, limit: int = 8):
    rec, idx = engine()
    return [rec.movie_card(i) for i in idx.search(q, min(limit, 20))]


@app.post("/api/recommend")
def recommend(req: RecoRequest):
    rec, _ = engine()
    if not req.description.strip() and not req.movie_ids:
        raise HTTPException(400, "Décris ce que tu cherches ou saisis au moins un film.")
    return rec.recommend(req.description, req.movie_ids, req.n)


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"→ http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
