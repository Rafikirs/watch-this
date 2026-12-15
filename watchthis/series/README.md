# Mode séries

Même principe que pour les films, mais pour les séries : tu saisis des séries que
tu as aimées, le site te propose des séries (et seulement des séries).

Tout le mode séries vit dans ce dossier (plus `tests/test_series.py`). Le code des
films n'est pas modifié : pour revenir en arrière, il suffit de supprimer les deux.

## Démarrage

Le mode films doit être construit avant (`python -m watchthis.build all`) : le style
des séries est appris sur les films du Tag Genome.

Dans `.env`, à côté de la clé TMDB (obligatoire ici), une clé Trakt gratuite
(facultative mais conseillée) : créer une application sur
https://trakt.tv/oauth/applications/new (redirect uri `urn:ietf:wg:oauth:2.0:oob`)
et copier son Client ID :

```
TRAKT_CLIENT_ID=...
```

```
python -m watchthis.series.build all   # ~40 min la première fois (Trakt est lent), tout est mis en cache
python -m watchthis.series.app         # films : http://127.0.0.1:8000   séries : http://127.0.0.1:8000/series
```

`--n 3000` pour un catalogue plus petit (défaut : les 5 000 séries les plus votées
sur TMDB, hors téléréalité, talk-shows, actualités et feuilletons).

## Comment ça marche

**Style.** Il n'existe pas de Tag Genome pour les séries. On apprend, sur les films
qu'il couvre, à prédire leurs scores d'étiquettes (« dark », « funny »,
« slow paced »…) à partir de ce qu'on sait d'un titre : synopsis, genres, mots-clés
TMDB, et surtout ses avis TMDB (leur embedding, et la fréquence de chaque étiquette
dans leur texte). On applique ensuite ces modèles aux séries. La qualité (corrélation
avec le vrai profil sur des films mis de côté) est affichée par le build.

**« Collaboratif ».** Pas de grande base publique de notes de séries : on utilise
les séries liées de Trakt (calculées d'après ce que regardent ses utilisateurs) et
les recommandations TMDB, comme un graphe (liens directs, plus un peu les liens à
deux pas).

**Classement.** Pour chaque série saisie : les 150 séries les plus proches en style
(cosinus ≥ 0,15), notées 45 % liens, 40 % style, 10 % note moyenne, 5 % mêmes
créateurs ou acteurs, moins une pénalité d'époque ; alternance entre les séries
saisies ; au moins 50 % de séries connues et 30 % de découvertes. Réglages en tête
de `recommender.py`.

## Fichiers

```
tmdb_tv.py      séries TMDB (liste, fiches, avis) et avis des films
trakt.py        séries liées Trakt
style.py        vecteurs de style appris sur le Tag Genome des films
links.py        graphe des séries liées
recommender.py  filtre de style, classement
build.py        construction (data/series, caches data/tmdb_tv, data/tmdb_reviews, data/trakt)
app.py          site films + séries (page /series, API /api/series/…)
static/         page séries
```
