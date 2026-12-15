"""Séries « liées » selon Trakt (calculées à partir de ce que regardent ses utilisateurs).

Clé gratuite : créer une application sur https://trakt.tv/oauth/applications/new,
puis mettre son Client ID dans .env (TRAKT_CLIENT_ID=…). Sans clé, on s'en passe.
Trakt limite à 1 000 requêtes par 5 minutes : on en fait au plus 3 par seconde.
"""
from __future__ import annotations

import json
import os
import time

from .paths import TRAKT_CACHE

BASE = "https://api.trakt.tv"
N_RELATED = 30
PAUSE = 0.34


def client_id() -> str | None:
    return os.environ.get("TRAKT_CLIENT_ID") or None


def _client():
    import httpx

    return httpx.Client(base_url=BASE, timeout=30, headers={
        "Content-Type": "application/json", "trakt-api-version": "2", "trakt-api-key": client_id() or ""})


def _call(client, path: str, **params):
    for attempt in range(5):
        try:
            r = client.get(path, params=params)
        except Exception:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429:
            time.sleep(float(r.headers.get("retry-after", 10)))
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (401, 403):
            raise SystemExit(f"Clé Trakt refusée ({r.status_code}). Vérifie TRAKT_CLIENT_ID.")
        r.raise_for_status()
        return r.json()
    return None


def related_for(client, tmdb_id: int, imdb_id: str = "") -> list[int]:
    """Identifiants TMDB des séries liées (dans l'ordre de Trakt)."""
    show = imdb_id
    if not show:
        hits = _call(client, f"/search/tmdb/{tmdb_id}", type="show") or []
        show = next((str(h["show"]["ids"]["trakt"]) for h in hits if h.get("show")), "")
        time.sleep(PAUSE)
    if not show:
        return []
    res = _call(client, f"/shows/{show}/related", limit=N_RELATED) or []
    time.sleep(PAUSE)
    return [int(s["ids"]["tmdb"]) for s in res if (s.get("ids") or {}).get("tmdb")]


def fetch_related(items: list[tuple[int, str]]) -> None:
    """Télécharge (avec cache) les séries liées de chaque (id TMDB, id IMDb)."""
    if not client_id():
        print("⚠ TRAKT_CLIENT_ID absente : séries liées Trakt ignorées (recommandations TMDB seules).")
        return
    TRAKT_CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(t, i) for t, i in items if not (TRAKT_CACHE / f"{t}.json").exists()]
    if not todo:
        return
    print(f"Séries liées Trakt pour {len(todo)} séries (≈ {len(todo) * PAUSE / 60:.0f} min la première fois) …")
    with _client() as client:
        for k, (t, imdb) in enumerate(todo, 1):
            rel = related_for(client, t, imdb)
            (TRAKT_CACHE / f"{t}.json").write_text(json.dumps(rel), encoding="utf-8")
            if k % 50 == 0 or k == len(todo):
                print(f"\r  Trakt : {k}/{len(todo)}", end="", flush=True)
    print()


def cached_related(tmdb_id: int) -> list[int] | None:
    p = TRAKT_CACHE / f"{int(tmdb_id)}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
