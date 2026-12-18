"""TV show API (/api/series/...), plugged into the movie site by watchthis/app.py.

The single page (watchthis/static) shows a Movies / TV shows toggle when this API answers.
Deleting watchthis/series removes the TV show mode: the toggle then stays hidden.
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ..data.tmdb import api_key
from ..search import TitleIndex
from . import paths
from .recommender import SeriesRecommender

router = APIRouter()


@lru_cache(maxsize=1)
def engine() -> tuple[SeriesRecommender, TitleIndex]:
    if not paths.STYLE_PATH.exists() or not paths.LINKS_PATH.exists():
        raise HTTPException(503, "TV show data missing: run `python -m watchthis.series.build all`.")
    rec = SeriesRecommender.load()
    return rec, TitleIndex(rec.cat.assign(n_ratings=rec.cat.vote_count))


class SeriesRequest(BaseModel):
    tmdb_ids: list[int] = Field(default_factory=list, max_length=30)
    n: int = Field(100, ge=1, le=100)


@router.get("/series", include_in_schema=False)
def page():
    """Old address of the TV show page: same page as the movies, in TV show mode."""
    return RedirectResponse("/#series")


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


if __name__ == "__main__":  # old launch command, kept as an alias of `python -m watchthis.app`
    from ..app import main

    main()
