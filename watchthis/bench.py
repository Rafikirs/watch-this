"""Banc d'essai « humain » : des requêtes écrites à la main, avec les films attendus.

    python -m watchthis.bench                       # bench/requetes.json
    python -m watchthis.bench --save bench/resultats/avant.json
    python -m watchthis.bench --compare bench/resultats/avant.json

Contrairement aux requêtes simulées de `train_ranker.py`, ce banc mesure ce que le
site promet : pour une description écrite comme on la taperait, les films proposés
sont-ils ceux qu'on jugerait bons ? Chaque requête du fichier JSON contient :

    {"id": "...", "description": "...", "films": ["titre (année)", ...],
     "attendus": [...], "hors_sujet": [...]}

Les titres sont retrouvés dans le catalogue avec la même recherche que le site ;
l'année entre parenthèses ou en fin de titre lève les ambiguïtés.

Mesures, par requête puis en moyenne :
- rappel@24 : part des films attendus présents dans les 24 résultats affichés ;
- précision@10 : films attendus parmi les 10 premiers, divisé par min(10, nombre d'attendus) ;
- hors-sujet@24 : nombre de films « hors sujet » affichés (0 idéalement) ;
- découvertes@10 : part de films peu connus dans les 10 premiers.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import config
from .recommender import Recommender
from .search import TitleIndex

DEFAULT = config.ROOT / "bench" / "requetes.json"
N_SHOWN = 24


def _resolve(idx: TitleIndex, title: str) -> int | None:
    q = re.sub(r"\((\d{4})\)\s*$", r"\1", title.strip())
    hits = idx.search(q, 1)
    return hits[0] if hits else None


def run(rec: Recommender, queries: list[dict], verbose: bool = True) -> dict:
    idx = TitleIndex(rec.cat)
    rows, missing = [], []
    for q in queries:
        def ids(key):
            out = []
            for t in q.get(key, []):
                i = _resolve(idx, t)
                if i is None:
                    missing.append(f"{q['id']} : {t}")
                else:
                    out.append(i)
            return out

        seeds, expected, off = ids("films"), set(ids("attendus")), set(ids("hors_sujet"))
        res = rec.recommend(q.get("description", ""), [int(rec.cat.movie_id[i]) for i in seeds], n=N_SHOWN)
        got = [rec.id_to_idx[r["movie_id"]] for r in res["results"] if r["movie_id"] is not None]
        top10 = got[:10]
        row = {
            "id": q["id"],
            "rappel@24": len(expected & set(got)) / len(expected) if expected else None,
            "précision@10": len(expected & set(top10)) / min(10, len(expected)) if expected else None,
            "hors-sujet@24": len(off & set(got)),
            "découvertes@10": float(np.mean([not rec.known[i] for i in top10])) if top10 else 0.0,
            "top5": [rec.cat.title[i] for i in got[:5]],
        }
        rows.append(row)
    keys = ["rappel@24", "précision@10", "hors-sujet@24", "découvertes@10"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        summary[k] = round(float(np.mean(vals)), 3) if vals else None
    if verbose:
        print(f"{'requête':<28}" + "".join(f"{k:>16}" for k in keys))
        for r in rows:
            cells = "".join(f"{'—' if r[k] is None else round(r[k], 2):>16}" for k in keys)
            print(f"{r['id'][:27]:<28}{cells}")
        print(f"{'MOYENNE':<28}" + "".join(f"{'—' if summary[k] is None else summary[k]:>16}" for k in keys))
        if missing:
            print("\n⚠ Titres introuvables dans le catalogue :\n  " + "\n  ".join(missing))
    return {"ranker": rec.ranker_name, "summary": summary, "queries": rows, "missing": missing}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", default=str(DEFAULT))
    p.add_argument("--save", help="enregistre les résultats (JSON) pour les comparer plus tard")
    p.add_argument("--compare", help="résultats enregistrés auparavant, à comparer à ceux-ci")
    args = p.parse_args(argv)
    queries = json.loads(Path(args.file).read_text(encoding="utf-8"))
    out = run(Recommender.load(), queries)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))["summary"]
        print("\nAvant → maintenant :")
        for k, v in out["summary"].items():
            print(f"  {k:<16} {old.get(k)} → {v}")


if __name__ == "__main__":
    main()
