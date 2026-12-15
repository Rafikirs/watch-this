"""Site with movies AND TV shows: `python -m watchthis.series.app` then http://127.0.0.1:8000/series

Adds a /series page and its API to the movie site (watchthis/app.py, unchanged).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..app import app
from ..data.tmdb import api_key
from ..search import TitleIndex
from . import paths
from .recommender import SeriesRecommender

STATIC = Path(__file__).parent / "static"
router = APIRouter()


@lru_cache(maxsize=1)
def engine() -> tuple[SeriesRecommender, TitleIndex]:
    if not paths.STYLE_PATH.exists() or not paths.LINKS_PATH.exists():
        raise HTTPException(503, "TV show data missing: run `python -m watchthis.series.build all`.")
    rec = SeriesRecommender.load()
    return rec, TitleIndex(rec.cat.assign(n_ratings=rec.cat.vote_count))


class SeriesRequest(BaseModel):
    tmdb_ids: list[int] = Field(default_factory=list, max_length=30)
    n: int = Field(24, ge=1, le=60)


@router.get("/series")
def page():
    return FileResponse(STATIC / "series.html")


@router.get("/api/series/status")
def status():
    rec, _ = engine()
    return {"series": int((~rec._seed_only).sum()), "tmdb_search": bool(api_key())}


@router.get("/api/series/search")
def search(q: str, limit: int = 8):
    """Catalog shows first, completed by the TMDB search."""
    rec, idx = engine()
    limit = min(limit, 20)
    out = [rec.card(i) for i in idx.search(q, limit) if not rec._seed_only[i]]
    if len(out) < limit and len(q.strip()) >= 3 and api_key():
        from . import tmdb_tv

        try:
            remote = tmdb_tv.search(q.strip(), limit)
        except Exception:
            remote = []
        seen = {c["tmdb_id"] for c in out}
        for m in remote:
            if m["id"] in seen or len(out) >= limit:
                continue
            seen.add(m["id"])
            out.append({
                "tmdb_id": m["id"], "external": True, "title": m.get("name") or m.get("original_name") or "?",
                "original_title": m.get("original_name") or "", "year": int(m["first_air_date"][:4]) if m.get("first_air_date") else None,
                "creators": [], "genres": [],
                "poster": f"https://image.tmdb.org/t/p/w342{m['poster_path']}" if m.get("poster_path") else None,
            })
    return out


@router.post("/api/series/recommend")
def recommend(req: SeriesRequest):
    rec, _ = engine()
    if not req.tmdb_ids:
        raise HTTPException(400, "Enter at least one show you liked.")
    return rec.recommend(req.tmdb_ids, req.n)


app.include_router(router)
app.mount("/series-static", StaticFiles(directory=STATIC), name="series-static")


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    print(f"→ movies: http://127.0.0.1:{port}   TV shows: http://127.0.0.1:{port}/series")
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
