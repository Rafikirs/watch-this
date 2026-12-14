"""Compréhension de la description, sans LLM : règles + expressions régulières.

On extrait des contraintes strictes (durée, époque, langue, genres voulus/exclus)
qui deviennent de simples filtres sur les métadonnées, et un texte « d'intention »
débarrassé des négations et des contraintes, qui part vers les embeddings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CURRENT_YEAR
from .text import GENRE_LABELS, LANG_LABELS, strip_accents

# --------------------------------------------------------------------------- lexiques
# (motif, genres) — l'ordre compte : les expressions composées d'abord.
HARD_GENRES: list[tuple[str, tuple[str, ...]]] = [
    (r"comedies? romantiques?|rom ?coms?|romantic comed(?:y|ies)", ("comedie", "romance")),
    (r"comedies? musicales?|musicals?|films? musica(?:l|ux)", ("musical",)),
    (r"comedies? dramatiques?|dramed(?:y|ies)", ("comedie", "drame")),
    (r"comedies? d'horreur|horror comed(?:y|ies)", ("comedie", "horreur")),
    (r"dessins? animes?|films? d'animation|animation|animes?|cartoons?|animated", ("animation",)),
    (r"science[ -]fiction|sci[ -]?fi|\bsf\b", ("sf",)),
    (r"films? noirs?|film[ -]noir", ("film-noir",)),
    (r"comedies?|comedy|comedies", ("comedie",)),
    (r"romances?|films? d'amour|histoires? d'amour|love stor(?:y|ies)", ("romance",)),
    (r"horreur|horror|epouvante|gore|slashers?", ("horreur",)),
    (r"thrillers?", ("thriller",)),
    (r"films? d'action|\baction\b", ("action",)),
    (r"aventures?|adventures?", ("aventure",)),
    (r"documentaires?|docus?|documentar(?:y|ies)", ("documentaire",)),
    (r"drames?|dramas?", ("drame",)),
    (r"fantasy|heroic fantasy|fantastique", ("fantastique",)),
    (r"policiers?|polars?|crime|gangsters?|mafia|braquages?|heists?", ("crime",)),
    (r"films? de guerre|war movies?|war films?", ("guerre",)),
    (r"westerns?", ("western",)),
    (r"mysteres?|myster(?:y|ies)|whodunit", ("mystere",)),
    (r"films? historiques?|historiques?|biopics?|period pieces?", ("histoire",)),
    (r"pour (?:les )?enfants|en famille|familial|for kids|family friendly|jeune public", ("famille",)),
]
SOFT_GENRES: list[tuple[str, tuple[str, ...]]] = [
    (r"droles?|marrants?|rigolos?|hilarants?|humour|funny|hilarious|absurdes?|loufoques?|decales?|feel ?good", ("comedie",)),
    (r"romantiques?|amoureu(?:x|se)|\bamour\b|romantic|\blove\b", ("romance",)),
    (r"flippants?|effrayants?|terrifiants?|fait peur|scary|creepy|angoissants?", ("horreur",)),
    (r"haletants?|tendus?|suspense|tension|twist", ("thriller",)),
    (r"futuristes?|espace|spatial|extraterrestres?|aliens?|robots?|dystopi\w*", ("sf",)),
    (r"magiques?|magie|dragons?|sorciers?|contes?", ("fantastique",)),
    (r"enquetes?|detectives?|inspecteur", ("mystere", "crime")),
    (r"tristes?|emouvants?|touchants?|bouleversants?|poignants?|melancoliques?", ("drame",)),
    (r"epiques?|quetes?", ("aventure",)),
    (r"explosions?|bastons?|combats?|courses? poursuites?", ("action",)),
    (r"(?<!apres-)(?<!apres )\bguerre\b|\bwar\b|soldats?|militaires?", ("guerre",)),
]
LANGUAGES: list[tuple[str, str]] = [
    (r"francais(?:e|es)?|francophones?|french|en vf", "fr"),
    (r"coreens?|coreennes?|korean", "ko"),
    (r"japonais(?:e|es)?|japanese|nippons?", "ja"),
    (r"italien(?:ne|s|nes)?|italian", "it"),
    (r"espagnols?|espagnoles?|spanish|hispaniques?", "es"),
    (r"allemand(?:e|s|es)?|german", "de"),
    (r"chinois(?:e|es)?|chinese|hong[ -]?kongais", "zh"),
    (r"indiens?|indiennes?|bollywood", "hi"),
    (r"suedois(?:e|es)?|swedish", "sv"),
    (r"danois(?:e|es)?|danish", "da"),
    (r"russes?|russian", "ru"),
    (r"iraniens?|iraniennes?|iranian", "fa"),
    (r"americains?|americaines?|hollywood(?:ien)?s?|anglais(?:e|es)?|britanniques?|british|english|american", "en"),
]

NEGATION = r"\b(?:pas|sans|aucune?|ni|jamais|evite[rz]?|surtout pas|no|not|without|except|sauf|hors|rien de|pas de|pas d)\b"

_W = r"(?<![a-z0-9])(?:{})(?![a-z0-9])"


@dataclass
class Constraints:
    max_runtime: float | None = None
    min_runtime: float | None = None
    year_min: int | None = None
    year_max: int | None = None
    include: list[frozenset[str]] = field(default_factory=list)   # au moins un groupe complet
    exclude: list[frozenset[str]] = field(default_factory=list)   # aucun groupe complet
    languages: set[str] = field(default_factory=set)
    exclude_languages: set[str] = field(default_factory=set)
    hints: set[str] = field(default_factory=set)         # genres souhaités (doux)
    avoid_hints: set[str] = field(default_factory=set)   # genres à éviter (doux)
    semantic_text: str = ""

    # ---------------------------------------------------------------- filtres
    def mask(self, cat: pd.DataFrame) -> np.ndarray:
        """Films qui respectent toutes les contraintes strictes.

        Une valeur inconnue (durée ou langue manquante) ne fait pas échouer le filtre.
        """
        m = np.ones(len(cat), dtype=bool)
        rt = cat["runtime"].to_numpy(dtype=float)
        if self.max_runtime is not None:
            m &= ~(rt > self.max_runtime)
        if self.min_runtime is not None:
            m &= ~(rt < self.min_runtime)
        yr = cat["year"].to_numpy(dtype=float)
        if self.year_min is not None:
            m &= ~(yr < self.year_min)
        if self.year_max is not None:
            m &= ~(yr > self.year_max)
        genres = cat["genres"]
        if self.include:
            m &= genres.map(lambda g: any(grp <= set(g) for grp in self.include)).to_numpy()
        if self.exclude:
            m &= ~genres.map(lambda g: any(grp <= set(g) for grp in self.exclude)).to_numpy()
        lang = cat["original_language"].to_numpy(dtype=object)
        known = lang != ""
        if self.languages:
            langs = self.languages | ({"cn"} if "zh" in self.languages else set())
            m &= ~known | np.isin(lang, list(langs))
        if self.exclude_languages:
            m &= ~np.isin(lang, list(self.exclude_languages))
        return m

    @property
    def wanted_genres(self) -> set[str]:
        return set().union(*self.include) | self.hints if self.include else set(self.hints)

    def describe(self) -> list[str]:
        """Résumé lisible des filtres compris, affiché dans l'interface."""
        out = []
        if self.max_runtime is not None:
            out.append(f"≤ {_fmt_min(self.max_runtime)}")
        if self.min_runtime is not None:
            out.append(f"≥ {_fmt_min(self.min_runtime)}")
        if self.year_min is not None and self.year_max is not None:
            out.append(f"{self.year_min}–{self.year_max}")
        elif self.year_min is not None:
            out.append(f"depuis {self.year_min}")
        elif self.year_max is not None:
            out.append(f"jusqu'à {self.year_max}")
        for grp in self.include:
            out.append(" + ".join(GENRE_LABELS.get(g, g) for g in sorted(grp)))
        for grp in self.exclude:
            out.append("sans " + " + ".join(GENRE_LABELS.get(g, g) for g in sorted(grp)))
        for lg in sorted(self.languages):
            out.append(f"en {LANG_LABELS.get(lg, lg)}")
        for lg in sorted(self.exclude_languages):
            out.append(f"pas en {LANG_LABELS.get(lg, lg)}")
        return out


def _fmt_min(m: float) -> str:
    m = int(m)
    return f"{m // 60} h {m % 60:02d}" if m >= 60 else f"{m} min"


# --------------------------------------------------------------------------- durée
_DUR = r"(\d+(?:[.,]\d+)?)\s*(h|heures?|hours?|hrs?|min|minutes?|mn)\s*(\d{1,2})?(?:\s*(?:min|minutes?|mn))?"


def _to_minutes(num: str, unit: str, extra: str | None) -> float:
    n = float(num.replace(",", "."))
    if unit.startswith(("h", "heure", "hour")):
        return n * 60 + (float(extra) if extra else 0)
    return n


def _parse_runtime(t: str, c: Constraints) -> str:
    def upper(m):
        c.max_runtime = _to_minutes(m.group(2), m.group(3), m.group(4))
        return " "

    def lower(m):
        c.min_runtime = _to_minutes(m.group(2), m.group(3), m.group(4))
        return " "

    t = re.sub(r"(moins d'|moins de|pas plus d'|pas plus de|max(?:imum)?|au plus|under|less than|<=?|maxi|en dessous de)\s*(?:une? )?" + _DUR, upper, t)
    t = re.sub(r"(plus d'|plus de|au moins|minimum|over|more than|>=?)\s*(?:une? )?" + _DUR, lower, t)
    t = re.sub(r"(moins d'|moins de|pas plus d'|pas plus de)\s*(?:une|1) heure et demie", lambda m: (setattr(c, "max_runtime", 90.0), " ")[1], t)
    t = re.sub(r"(moins d'|moins de|pas plus d'|pas plus de)\s*(?:une|1) heure", lambda m: (setattr(c, "max_runtime", 60.0), " ")[1], t)

    def short(m, minutes):
        if c.max_runtime is None:
            c.max_runtime = minutes
        return " "

    t = re.sub(r"\btres courts?\b|\btres courte?s?\b|\bvery short\b", lambda m: short(m, 90.0), t)
    t = re.sub(r"\bpas trop longs?\b|\bpas trop longues?\b|\bcourts?\b|\bcourtes?\b|\bshort\b|\brapide a regarder\b", lambda m: short(m, 100.0), t)

    def long_(m):
        if c.min_runtime is None:
            c.min_runtime = 140.0
        return " "

    t = re.sub(r"\b(?:un long film|films? longs?|assez longs?|tres longs?|fleuves?|long movie)\b", long_, t)
    return t


# --------------------------------------------------------------------------- époque
_DECADE = r"(?:annees|annee|decennie)\s+((?:19|20)?\d0)(?:\s*(?:et|ou|,|-|a)\s*((?:19|20)?\d0))?|\b((?:19|20)?\d0)'?s\b"


def _decade_year(s: str) -> int:
    d = int(s)
    if d < 100:
        d += 2000 if d < 30 else 1900
    return d


def _parse_years(t: str, c: Constraints) -> str:
    def decade(m):
        ds = [_decade_year(x) for x in m.groups() if x]
        lo, hi = min(ds), max(ds) + 9
        c.year_min = lo if c.year_min is None else min(c.year_min, lo)
        c.year_max = hi if c.year_max is None else max(c.year_max, hi)
        return " "

    t = re.sub(_DECADE, decade, t)

    def between(m):
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        c.year_min, c.year_max = a, b
        return " "

    t = re.sub(r"\b(?:entre|between)\s+((?:19|20)\d\d)\s+(?:et|and)\s+((?:19|20)\d\d)\b", between, t)
    t = re.sub(r"\b(?:avant|before|anterieur a)\s+((?:19|20)\d\d)\b", lambda m: (setattr(c, "year_max", int(m.group(1)) - 1), " ")[1], t)
    t = re.sub(r"\b(?:apres|after|posterieur a)\s+((?:19|20)\d\d)\b", lambda m: (setattr(c, "year_min", int(m.group(1)) + 1), " ")[1], t)
    t = re.sub(r"\b(?:depuis|since|a partir de)\s+((?:19|20)\d\d)\b", lambda m: (setattr(c, "year_min", int(m.group(1))), " ")[1], t)
    t = re.sub(r"\b(?:sorti |sortie )?(?:en|in)\s+((?:19|20)\d\d)\b", lambda m: (setattr(c, "year_min", int(m.group(1))), setattr(c, "year_max", int(m.group(1))), " ")[2], t)

    if re.search(r"\b(?:pas|plus) (?:tres |trop )?recents?\b", t):
        t = re.sub(r"\b(?:pas|plus) (?:tres |trop )?recents?\b", " ", t)
        c.year_max = c.year_max or CURRENT_YEAR - 15
    if re.search(r"\b(?:recents?|recentes?|nouveaux?|nouvelles?|recent|new release)\b", t):
        c.year_min = c.year_min or CURRENT_YEAR - 8
        t = re.sub(r"\b(?:recents?|recentes?|recent)\b", " ", t)
    if re.search(r"\b(?:vieux films?|vieilles? films?|films? anciens?|anciens? films?|old movies?|old films?)\b", t):
        c.year_max = c.year_max or 1985
    if re.search(r"\bnoir et blanc\b|\bblack and white\b", t):
        c.year_max = c.year_max or 1965
    return t


# --------------------------------------------------------------------------- genres / langues
def _scan(segment: str, negated: bool, c: Constraints) -> str:
    """Cherche genres et langues dans un segment ; renvoie le segment privé des genres stricts."""
    seg = segment
    for pat, genres in HARD_GENRES:
        rx = re.compile(_W.format(pat))
        if rx.search(seg):
            grp = frozenset(genres)
            (c.exclude if negated else c.include).append(grp)
            seg = rx.sub(" ", seg)
    for pat, genres in SOFT_GENRES:
        if re.search(_W.format(pat), seg):
            (c.avoid_hints if negated else c.hints).update(genres)
            if negated and genres == ("guerre",):  # « pas de guerre » : exclusion nette
                c.exclude.append(frozenset(genres))
    for pat, lang in LANGUAGES:
        if re.search(_W.format(pat), seg):
            (c.exclude_languages if negated else c.languages).add(lang)
    return seg


def parse(description: str) -> Constraints:
    c = Constraints()
    raw = (description or "").strip()
    if not raw:
        return c
    t = strip_accents(raw.lower()).replace("’", "'")
    t = re.sub(r"[\"«»()\[\]]", " ", t)
    t = _parse_runtime(t, c)
    t = _parse_years(t, c)

    positive_parts: list[str] = []
    # Les clauses coupent la portée d'une négation ; « ni » la prolonge.
    for clause in re.split(r"[.;!?\n]|,|\bmais\b|\bbut\b|\bpar contre\b|\bplutot\b", t):
        for piece in re.split(r"\bet\b(?!\s+(?:pas|sans|ni)\b)|\band\b(?!\s+(?:no|not|without)\b)", clause):
            m = re.search(NEGATION, piece)
            if m:
                before, after = piece[: m.start()], piece[m.end():]
                positive_parts.append(_scan(before, False, c))
                _scan(after, True, c)
            else:
                positive_parts.append(_scan(piece, False, c))

    # dédoublonnage en conservant l'ordre
    c.include = list(dict.fromkeys(c.include))
    c.exclude = list(dict.fromkeys(c.exclude))
    c.include = [g for g in c.include if g not in c.exclude]
    # Plusieurs genres sans « ou » : on les veut tous à la fois (« comédie familiale »).
    if len(c.include) > 1 and not re.search(r"\b(?:ou|or)\b", t):
        c.include = [frozenset().union(*c.include)]
    c.hints -= c.avoid_hints
    # Le texte d'intention garde l'ambiance + les genres demandés (utile pour l'embedding).
    pieces = [re.sub(r"\s+", " ", p).strip(" ,'-") for p in positive_parts]
    words = [p for p in pieces if p]
    genre_words = [GENRE_LABELS[g].lower() for grp in c.include for g in sorted(grp)]
    genre_words += [GENRE_LABELS[g].lower() for g in sorted(c.hints) if GENRE_LABELS[g].lower() not in genre_words]
    sem = " ".join(dict.fromkeys(genre_words + words))
    sem = re.sub(r"\b(?:je|j'|veux|voudrais|cherche|un|une|des|le|la|les|de|du|d'|film|films|movie|a|qui|soit|avec|est|on|me|moi|pour|ce|soir|regarder|voir|truc|ou|et|or|and|quelque|chose)\b", " ", sem)
    sem = re.sub(r"\s+", " ", sem).strip()
    c.semantic_text = _restore_accents(sem, raw) if len(sem) >= 3 else ""
    return c


def _restore_accents(text: str, raw: str) -> str:
    """Remet les accents de la saisie d'origine (l'analyse travaille sans accents).

    Le modèle d'embeddings ne reconnaît pas « hantee » ou « emouvant » : sans
    accents, ces mots tombent sur des films sans rapport.
    """
    orig: dict[str, str] = {}
    for w in re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*", raw.lower().replace("’", "'")):
        orig.setdefault(strip_accents(w), w)
    return " ".join(orig.get(w, w) for w in text.split())
