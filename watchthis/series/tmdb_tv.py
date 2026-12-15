"""Séries TMDB : liste des plus votées, fiches détaillées, avis ; avis des films.

Chaque réponse est mise en cache sur disque : relancer ne retélécharge que ce qui manque.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd

from ..data.tmdb import _auth, api_key
from .paths import MOVIE_REVIEWS_CACHE, TV_CACHE

BASE = "https://api.themoviedb.org/3"
# Genres TMDB des séries -> clés de genres du projet (les mêmes que pour les films).
TV_GENRES = {
    10759: ["action", "aventure"], 16: ["animation"], 35: ["comedie"], 80: ["crime"],
    99: ["documentaire"], 18: ["drame"], 10751: ["famille"], 10762: ["famille"],
    9648: ["mystere"], 10765: ["sf", "fantastique"], 10768: ["guerre"], 37: ["western"],
}
EXCLUDED_GENRES = "10763,10764,10766,10767"  # actualités, téléréalité, feuilletons, talk-shows
MAX_REVIEWS = 10
REVIEW_CHARS = 3000


def _key() -> str:
    key = api_key()
    if not key:
        raise SystemExit("TMDB_API_KEY absente : le mode séries a besoin de TMDB (voir README).")
    return key


def _get(path: str, **params) -> dict:
    import httpx

    headers, auth = _auth(_key())
    r = httpx.get(BASE + path, headers=headers, params={**auth, **params}, timeout=30)
    r.raise_for_status()
    return r.json()


def discover(n: int, min_votes: int = 100) -> list[int]:
    """Identifiants TMDB des `n` séries les plus votées (hors téléréalité, talk-shows…)."""
    ids: list[int] = []
    page = 1
    while len(ids) < n and page <= 500:
        data = _get("/discover/tv", sort_by="vote_count.desc", page=page, without_genres=EXCLUDED_GENRES,
                    **{"vote_count.gte": min_votes})
        for m in data.get("results", []):
            if len(ids) < n:
                ids.append(int(m["id"]))
        if page >= data.get("total_pages", 1):
            break
        page += 1
    return ids


def search(query: str, limit: int = 8) -> list[dict]:
    res = _get("/search/tv", query=query, language="fr-FR").get("results", [])
    return sorted(res, key=lambda m: -(m.get("vote_count") or 0))[:limit]


# ---------------------------------------------------------------- téléchargement en parallèle
async def _fetch_all(items: list[tuple[str, Path]], params: dict, slim, label: str,
                     concurrency: int = 16) -> None:
    import httpx

    headers, auth = _auth(_key())
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async with httpx.AsyncClient(base_url=BASE, headers=headers, timeout=30) as client:

        async def one(path: str, out: Path) -> None:
            nonlocal done
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.get(path, params={**auth, **params})
                    except httpx.HTTPError:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    if r.status_code == 429:
                        await asyncio.sleep(float(r.headers.get("retry-after", 2)))
                        continue
                    if r.status_code == 404:
                        out.write_text("{}", encoding="utf-8")
                    elif r.status_code == 401:
                        raise SystemExit("Clé TMDB refusée (401). Vérifie TMDB_API_KEY.")
                    elif r.is_success:
                        out.write_text(json.dumps(slim(r.json()), ensure_ascii=False), encoding="utf-8")
                    break
            done += 1
            if done % 200 == 0 or done == len(items):
                print(f"\r  {label} : {done}/{len(items)}", end="", flush=True)

        await asyncio.gather(*(one(p, o) for p, o in items))
    print()


def _reviews(d: dict) -> list[str]:
    res = (d.get("reviews") or d).get("results", []) if isinstance(d, dict) else []
    return [(x.get("content") or "")[:REVIEW_CHARS] for x in res[:MAX_REVIEWS] if x.get("content")]


def slim_tv(d: dict) -> dict:
    """Ne garde que ce qui sert d'une fiche série TMDB."""
    fr = next((t["data"] for t in d.get("translations", {}).get("translations", [])
               if t.get("iso_639_1") == "fr"), {})
    cast = sorted(d.get("aggregate_credits", d.get("credits", {})).get("cast", []),
                  key=lambda c: c.get("order", 99))
    runtimes = d.get("episode_run_time") or []
    return {
        "name": d.get("name") or d.get("original_name") or "",
        "original_name": d.get("original_name") or "",
        "name_fr": fr.get("name") or "",
        "overview": d.get("overview") or "",
        "overview_fr": fr.get("overview") or "",
        "first_air_date": d.get("first_air_date") or "",
        "last_air_date": d.get("last_air_date") or "",
        "status": d.get("status") or "",
        "n_seasons": d.get("number_of_seasons") or 0,
        "episode_runtime": runtimes[0] if runtimes else None,
        "genre_ids": [g["id"] for g in d.get("genres", [])],
        "created_by": [c["name"] for c in d.get("created_by", [])],
        "networks": [n["name"] for n in d.get("networks", [])][:3],
        "cast": [c["name"] for c in cast[:8]],
        "keywords": [k["name"] for k in d.get("keywords", {}).get("results", [])][:25],
        "original_language": d.get("original_language") or "",
        "origin_country": d.get("origin_country") or [],
        "poster_path": d.get("poster_path") or "",
        "vote_count": d.get("vote_count") or 0,
        "vote_average": d.get("vote_average") or 0.0,
        "imdb_id": (d.get("external_ids") or {}).get("imdb_id") or "",
        "recommendations": [int(m["id"]) for m in d.get("recommendations", {}).get("results", [])],
        "similar": [int(m["id"]) for m in d.get("similar", {}).get("results", [])],
        "reviews": _reviews(d),
    }


TV_PARAMS = {"append_to_response": "aggregate_credits,keywords,translations,recommendations,similar,reviews,external_ids"}


def fetch_series(ids: list[int]) -> None:
    TV_CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(f"/tv/{t}", TV_CACHE / f"{t}.json") for t in ids if not (TV_CACHE / f"{t}.json").exists()]
    if todo:
        print(f"Fiches TMDB de {len(todo)} séries (cache : {TV_CACHE}) …")
        asyncio.run(_fetch_all(todo, TV_PARAMS, slim_tv, "séries"))


def details(tid: int) -> dict:
    """Fiche d'une série (cache, sinon TMDB)."""
    p = TV_CACHE / f"{int(tid)}.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        if d:
            return d
    d = slim_tv(_get(f"/tv/{int(tid)}", **TV_PARAMS))
    TV_CACHE.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return d


def fetch_movie_reviews(tmdb_ids: list[int]) -> None:
    """Avis TMDB des films (en anglais surtout) : servent à apprendre le style à partir du texte."""
    MOVIE_REVIEWS_CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(f"/movie/{t}/reviews", MOVIE_REVIEWS_CACHE / f"{t}.json") for t in tmdb_ids
            if not (MOVIE_REVIEWS_CACHE / f"{t}.json").exists()]
    if todo:
        print(f"Avis TMDB de {len(todo)} films (cache : {MOVIE_REVIEWS_CACHE}) …")
        asyncio.run(_fetch_all(todo, {}, lambda d: {"reviews": _reviews(d)}, "avis de films"))


def movie_reviews(tmdb_id) -> list[str]:
    if pd.isna(tmdb_id):
        return []
    p = MOVIE_REVIEWS_CACHE / f"{int(tmdb_id)}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("reviews", [])


def catalog_row(tid: int, d: dict) -> dict:
    """Ligne de catalogue d'une série, avec les mêmes noms de colonnes que les films quand c'est possible."""
    genres = sorted({g for i in d.get("genre_ids", []) for g in TV_GENRES.get(i, [])})
    year = float(d["first_air_date"][:4]) if d.get("first_air_date") else float("nan")
    end = float(d["last_air_date"][:4]) if d.get("last_air_date") else year
    return {
        "tmdb_id": int(tid), "title": d.get("name") or "?", "title_fr": d.get("name_fr") or "",
        "original_title": d.get("original_name") or "", "alt_titles": [],
        "year": year, "year_end": end, "status": d.get("status") or "",
        "n_seasons": int(d.get("n_seasons") or 0), "runtime": d.get("episode_runtime"),
        "genres": genres, "overview": d.get("overview") or "", "overview_fr": d.get("overview_fr") or "",
        "keywords": d.get("keywords") or [], "tags": [],
        "created_by": d.get("created_by") or [], "cast": d.get("cast") or [], "networks": d.get("networks") or [],
        "original_language": d.get("original_language") or "", "poster_path": d.get("poster_path") or "",
        "vote_count": int(d.get("vote_count") or 0), "vote_average": float(d.get("vote_average") or 0.0),
        "imdb_id": d.get("imdb_id") or "",
        "recommendations": d.get("recommendations") or [], "similar": d.get("similar") or [],
        "reviews": d.get("reviews") or [],
    }


def load_catalog(ids: list[int]) -> pd.DataFrame:
    rows = []
    for t in ids:
        p = TV_CACHE / f"{t}.json"
        d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if d and d.get("name"):
            rows.append(catalog_row(t, d))
    return pd.DataFrame(rows)
