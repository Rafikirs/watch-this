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
from .data import tmdb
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
    tmdb_ids: list[int] = Field(default_factory=list, max_length=30)  # films hors catalogue
    n: int = Field(20, ge=1, le=60)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    rec, _ = engine()
    return {
        "movies": len(rec.cat),
        "year_max": int(rec.cat.year[~rec._seed_only].max()) if rec.cat.year.notna().any() else None,
        "tmdb_search": bool(tmdb.api_key()),
        "enriched": rec.enriched,
        "sources": {"A": True, "B": rec.collab is not None, "C": rec.graph is not None},
        "ranker": rec.ranker_name,
        "metrics": load_metrics().get("metrics", {}),
    }


@app.get("/api/search")
def search(q: str, limit: int = 8):
    """Titres du catalogue d'abord, complétés par la recherche TMDB (tous les films)."""
    rec, idx = engine()
    limit = min(limit, 20)
    hits = [i for i in idx.search(q, limit) if not rec._seed_only[i]]
    out = [rec.movie_card(i) for i in hits]
    if len(out) < limit and len(q.strip()) >= 3 and tmdb.api_key():
        try:
            remote = tmdb.search(q.strip(), limit)
        except Exception:
            remote = []
        seen = {c["tmdb_id"] for c in out}
        for m in remote:
            if m["id"] in seen or len(out) >= limit:
                continue
            seen.add(m["id"])
            i = rec.tmdb_to_idx.get(m["id"])
            if i is not None and not rec._seed_only[i]:
                out.append(rec.movie_card(i))
                continue
            out.append({
                "movie_id": None, "tmdb_id": m["id"], "external": True,
                "title": m.get("title") or m.get("original_title") or "?",
                "title_fr": "", "original_title": m.get("original_title") or "",
                "year": int(m["release_date"][:4]) if m.get("release_date") else None,
                "runtime": None, "genres": [], "directors": [],
                "poster": f"https://image.tmdb.org/t/p/w342{m['poster_path']}" if m.get("poster_path") else None,
            })
    return out


@app.post("/api/recommend")
def recommend(req: RecoRequest):
    rec, _ = engine()
    if not req.description.strip() and not req.movie_ids and not req.tmdb_ids:
        raise HTTPException(400, "Décris ce que tu cherches ou saisis au moins un film.")
    return rec.recommend(req.description, req.movie_ids, req.n, tmdb_ids=req.tmdb_ids)


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"→ http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
