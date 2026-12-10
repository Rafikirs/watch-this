"""Enrichissement facultatif via l'API TMDB (gratuite, clé requise).

Apporte : synopsis, durée, langue originale, réalisateur·rices, scénaristes,
casting, mots-clés, collection, titre français et affiche. Chaque réponse est
mise en cache sur disque : relancer l'étape ne refait que les films manquants.
"""
from __future__ import annotations

import asyncio
import json
import os

import pandas as pd

from ..config import TMDB_CACHE

TMDB_GENRES = {
    28: "action", 12: "aventure", 16: "animation", 35: "comedie", 80: "crime",
    99: "documentaire", 18: "drame", 10751: "famille", 14: "fantastique",
    36: "histoire", 27: "horreur", 10402: "musical", 9648: "mystere",
    10749: "romance", 878: "sf", 53: "thriller", 10752: "guerre", 37: "western",
}


def api_key() -> str | None:
    return os.environ.get("TMDB_API_KEY") or None


def _auth(key: str) -> tuple[dict, dict]:
    if key.startswith("eyJ"):  # jeton « API Read Access Token » (v4)
        return {"Authorization": f"Bearer {key}"}, {}
    return {}, {"api_key": key}  # clé API v3


async def _fetch_all(ids: list[int], key: str, concurrency: int = 16) -> None:
    import httpx

    TMDB_CACHE.mkdir(parents=True, exist_ok=True)
    headers, params = _auth(key)
    params["append_to_response"] = "credits,keywords,translations"
    sem = asyncio.Semaphore(concurrency)
    done = 0

    async with httpx.AsyncClient(base_url="https://api.themoviedb.org/3", headers=headers, timeout=30) as client:

        async def one(tid: int) -> None:
            nonlocal done
            path = TMDB_CACHE / f"{tid}.json"
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.get(f"/movie/{tid}", params=params)
                    except httpx.HTTPError:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    if r.status_code == 429:
                        await asyncio.sleep(float(r.headers.get("retry-after", 2)))
                        continue
                    if r.status_code == 404:
                        path.write_text("{}")
                    elif r.status_code == 401:
                        raise SystemExit("Clé TMDB refusée (401). Vérifie TMDB_API_KEY.")
                    elif r.is_success:
                        path.write_text(json.dumps(_slim(r.json())))
                    break
            done += 1
            if done % 200 == 0 or done == len(ids):
                print(f"\r  TMDB : {done}/{len(ids)}", end="", flush=True)

        await asyncio.gather(*(one(t) for t in ids))
    print()


def _slim(d: dict) -> dict:
    """Ne garde que ce qui sert, pour un cache léger."""
    credits = d.get("credits", {})
    fr = next(
        (t["data"] for t in d.get("translations", {}).get("translations", []) if t.get("iso_639_1") == "fr"),
        {},
    )
    return {
        "title": d.get("title") or "",
        "vote_count": d.get("vote_count") or 0,
        "vote_average": d.get("vote_average") or 0.0,
        "overview": d.get("overview") or "",
        "overview_fr": fr.get("overview") or "",
        "title_fr": fr.get("title") or "",
        "original_title": d.get("original_title") or "",
        "original_language": d.get("original_language") or "",
        "runtime": d.get("runtime") or None,
        "release_date": d.get("release_date") or "",
        "poster_path": d.get("poster_path") or "",
        "genre_ids": [g["id"] for g in d.get("genres", [])],
        "collection": (d.get("belongs_to_collection") or {}).get("name") or "",
        "directors": [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"],
        "writers": [c["name"] for c in credits.get("crew", []) if c.get("department") == "Writing"][:4],
        "cast": [c["name"] for c in sorted(credits.get("cast", []), key=lambda c: c.get("order", 99))[:8]],
        "keywords": [k["name"] for k in d.get("keywords", {}).get("keywords", [])][:25],
    }


def enrich(movies: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les colonnes TMDB au catalogue (télécharge ce qui manque si une clé est fournie)."""
    key = api_key()
    ids = [int(t) for t in movies.tmdb_id.dropna().unique()]
    missing = [t for t in ids if not (TMDB_CACHE / f"{t}.json").exists()]
    if missing and key:
        print(f"Enrichissement TMDB de {len(missing)} films (cache : {TMDB_CACHE}) …")
        asyncio.run(_fetch_all(missing, key))
    elif missing:
        print(
            f"⚠ TMDB_API_KEY absente : {len(missing)} films sans synopsis/durée/casting. "
            "Le site marche quand même, mais en mode dégradé (voir README)."
        )

    rows = []
    for t in movies.tmdb_id:
        p = TMDB_CACHE / f"{int(t)}.json" if pd.notna(t) else None
        rows.append(json.loads(p.read_text()) if p and p.exists() else {})
    info = pd.DataFrame(rows, index=movies.index)

    out = movies.copy()
    for col, default in [
        ("overview", ""), ("overview_fr", ""), ("title_fr", ""), ("original_title", ""),
        ("original_language", ""), ("poster_path", ""), ("collection", ""),
    ]:
        out[col] = info[col].fillna(default) if col in info else default
    out["runtime"] = pd.to_numeric(info["runtime"], errors="coerce") if "runtime" in info else float("nan")
    out.loc[out.runtime <= 0, "runtime"] = float("nan")
    for col in ["directors", "writers", "cast", "keywords"]:
        vals = info[col] if col in info else pd.Series([None] * len(out), index=out.index)
        out[col] = vals.map(lambda x: x if isinstance(x, list) else [])
    gids = info["genre_ids"] if "genre_ids" in info else pd.Series([None] * len(out), index=out.index)
    out["genres"] = [
        sorted(set(g) | {TMDB_GENRES[i] for i in (ids_ or []) if i in TMDB_GENRES})
        for g, ids_ in zip(out.genres, gids.map(lambda x: x if isinstance(x, list) else []))
    ]
    out["enriched"] = info.get("overview", pd.Series(index=out.index)).notna()
    return out


# --------------------------------------------------------------------------- appels ponctuels
def _get(path: str, **params) -> dict:
    import httpx

    key = api_key()
    if not key:
        raise RuntimeError("TMDB_API_KEY absente")
    headers, auth = _auth(key)
    r = httpx.get(f"https://api.themoviedb.org/3{path}", params={**auth, **params}, headers=headers, timeout=10)
    r.raise_for_status()
    return r.json()


def search(query: str, limit: int = 8) -> list[dict]:
    """Recherche TMDB (titres français et originaux)."""
    res = _get("/search/movie", query=query, language="fr-FR", include_adult="false").get("results", [])
    res.sort(key=lambda m: -(m.get("popularity") or 0))
    return res[:limit]


def details(tid: int) -> dict:
    """Détails d'un film (mis en cache sur disque comme pendant le build)."""
    path = TMDB_CACHE / f"{tid}.json"
    if path.exists():
        d = json.loads(path.read_text())
        if d.get("title") or not d:
            return d
    d = _slim(_get(f"/movie/{tid}", append_to_response="credits,keywords,translations"))
    TMDB_CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    return d


EXTRA_ID_OFFSET = 10_000_000  # identifiants des films ajoutés depuis TMDB (hors MovieLens)


def catalog_row(tid: int, d: dict) -> dict:
    """Ligne de catalogue pour un film connu seulement de TMDB."""
    year = float(d["release_date"][:4]) if d.get("release_date") else float("nan")
    rt = d.get("runtime")
    return {
        "movie_id": EXTRA_ID_OFFSET + int(tid), "title": d.get("title") or d.get("original_title") or "?",
        "alt_titles": [], "year": year,
        "genres": sorted({TMDB_GENRES[i] for i in d.get("genre_ids", []) if i in TMDB_GENRES}),
        "tmdb_id": float(tid), "imdb_id": "", "tags": [],
        "overview": d.get("overview", ""), "overview_fr": d.get("overview_fr", ""),
        "title_fr": d.get("title_fr", ""), "original_title": d.get("original_title", ""),
        "original_language": d.get("original_language", ""), "poster_path": d.get("poster_path", ""),
        "collection": d.get("collection", ""), "runtime": float(rt) if rt else float("nan"),
        "directors": d.get("directors", []), "writers": d.get("writers", []), "cast": d.get("cast", []),
        "keywords": d.get("keywords", []), "enriched": True,
        # La note TMDB (sur 10) remplace la note MovieLens (sur 5) ; ses votes, le nombre de notes.
        "n_ratings": int(d.get("vote_count") or 0), "mean_rating": float(d.get("vote_average") or 0) / 2,
        "source": "tmdb",
    }


def recent_extras(after_year: int, n: int, min_votes: int = 150, exclude: set[int] | None = None) -> pd.DataFrame:
    """Films TMDB sortis depuis `after_year` (les plus votés), absents de MovieLens."""
    exclude = exclude or set()
    ids: list[int] = []
    page = 1
    while len(ids) < n and page <= 500:
        data = _get("/discover/movie", sort_by="vote_count.desc", page=page, include_adult="false",
                    **{"primary_release_date.gte": f"{after_year}-01-01", "vote_count.gte": min_votes})
        for m in data.get("results", []):
            if m["id"] not in exclude and len(ids) < n:
                ids.append(m["id"])
        if page >= data.get("total_pages", 0):
            break
        page += 1
    missing = [t for t in ids if not (TMDB_CACHE / f"{t}.json").exists()
               or not json.loads((TMDB_CACHE / f"{t}.json").read_text()).get("title")]
    if missing:
        print(f"Téléchargement de {len(missing)} films récents depuis TMDB …")
        asyncio.run(_fetch_all(missing, api_key()))
    rows = [catalog_row(t, json.loads((TMDB_CACHE / f"{t}.json").read_text())) for t in ids]
    return pd.DataFrame([r for r in rows if r["title"] != "?"])
