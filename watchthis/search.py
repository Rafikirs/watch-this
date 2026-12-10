"""Recherche de titres pour l'autocomplétion des encadrés « film aimé »."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .text import norm


class TitleIndex:
    def __init__(self, cat: pd.DataFrame):
        self.names: list[list[str]] = []
        for r in cat.itertuples(index=False):
            variants = [r.title, *r.alt_titles, r.title_fr, r.original_title]
            self.names.append(list(dict.fromkeys(norm(v) for v in variants if v)))
        self.pop = np.log1p(cat.n_ratings.to_numpy(dtype=float))
        self.years = cat.year.to_numpy(dtype=float)

    def search(self, q: str, limit: int = 8) -> list[int]:
        qn = norm(q)
        if len(qn) < 2:
            return []
        year = None
        parts = qn.split()
        if parts and parts[-1].isdigit() and len(parts[-1]) == 4 and len(parts) > 1:
            year, qn = int(parts[-1]), " ".join(parts[:-1])
        words = qn.split()
        best = np.zeros(len(self.names))
        for i, names in enumerate(self.names):
            s = 0.0
            for n in names:
                if n == qn:
                    s = max(s, 4.0)
                elif n.startswith(qn):
                    s = max(s, 3.0)
                elif (" " + n).find(" " + qn) >= 0:
                    s = max(s, 2.0)
                elif all((" " + n).find(" " + w) >= 0 for w in words):
                    s = max(s, 1.0)
            best[i] = s
        if year is not None:
            best[self.years != year] *= 0.5
        cand = np.flatnonzero(best > 0)
        order = cand[np.lexsort((-self.pop[cand], -best[cand]))]
        return [int(i) for i in order[:limit]]
