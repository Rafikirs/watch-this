# watch-this

Un petit site **local** de recommandation de films. Tu saisis des films que tu as
aimés (un nouvel encadré apparaît après chaque film), et le site te propose des
films **du même style**, que les gens qui ont aimé tes films ont aussi aimés.

Aucun LLM, aucun service payant : tout tourne sur ta machine.

## Démarrage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Facultatif mais fortement conseillé : clé gratuite sur https://www.themoviedb.org/settings/api
cp .env.example .env           # puis colle ta clé dans .env (ce fichier n'est jamais versionné)

python -m watchthis.build all  # télécharge MovieLens et le Tag Genome, enrichit, calcule tout
python -m watchthis.app        # → http://127.0.0.1:8000
```

Options utiles :

| Commande | Effet |
| --- | --- |
| `build all --dataset small` | MovieLens « latest-small » (~9 000 films, 100 000 notes) : quelques minutes, mais ALS moins bon |
| `build all` (défaut `32m`) | MovieLens 32M, films avec au moins 50 notes (~15 000 films). Compter ~15–30 min la première fois |
| `build all --min-ratings 20` | catalogue plus large |
| `build all --tmdb-extra 5000` | nombre de films TMDB récents ajoutés au catalogue (défaut 3000, `0` pour aucun) |
| `build all --synthetic` | données inventées, pour essayer le site sans réseau |
| `build style` | ne refaire qu'une étape (`catalog`, `embed`, `als`, `style`, `eval`) |

La clé TMDB est lue dans le fichier `.env` à la racine du projet (ou dans la
variable d'environnement `TMDB_API_KEY`, qui est prioritaire). Ne la mets jamais
dans un fichier suivi par git.

Tout est écrit dans `data/` (ignoré par git). Les réponses TMDB sont mises en cache :
relancer ne retélécharge que ce qui manque.

**Films récents et films hors catalogue.** MovieLens s'arrête à sa date de
publication (2018 pour `small`, fin 2023 pour `32m`). Avec une clé TMDB, le build
ajoute les films TMDB les plus votés sortis depuis (option `--tmdb-extra`). Dans
les encadrés « film aimé », la recherche interroge aussi TMDB : **n'importe quel
film** peut être saisi. S'il n'est pas dans le catalogue, il est ajouté à la volée.

**Sans clé TMDB**, le site fonctionne en mode dégradé : pas de synopsis, d'affiches
ni de casting, et le style des films que le Tag Genome ne couvre pas est estimé
moins bien.

## Comment ça marche

Deux idées : **le style** (est-ce que ce film ressemble à celui que tu as aimé ?)
et **le collaboratif** (est-ce que les gens qui ont aimé ton film ont aimé celui-ci ?).
Le style décide de ce qui peut être proposé ; le collaboratif classe.

**Vecteurs de style (`sources/style.py`).** Le
[Tag Genome 2021](https://grouplens.org/datasets/movielens/tag-genome-2021/) de
MovieLens note environ 9 700 films de 0 à 1 sur 1 084 étiquettes (« feel-good »,
« atmospheric », « dark », « quirky », « twist ending »…). Chaque film devient un
vecteur de style ; deux films se ressemblent si leurs vecteurs centrés sont proches
(cosinus). Les étiquettes qui sont des noms de personnes (« tom hanks ») sont
retirées. Pour les films que le genome ne couvre pas, le vecteur est estimé par
régression ridge à partir de l'embedding du synopsis, des genres, des mots-clés
TMDB et, quand le film a des notes MovieLens, de ses facteurs ALS. Un vecteur
estimé compte un peu moins (× 0,9) qu'un vecteur mesuré.

**Collaboratif (`sources/collaborative.py`).** ALS implicite sur les notes
MovieLens ≥ 3,5. Un film saisi devient un « utilisateur » d'un seul film (fold-in) ;
ses scores sont amortis par la norme des vecteurs pour ne pas favoriser
systématiquement les films très notés. Un film saisi sans notes MovieLens passe par
ses 5 plus proches voisins de style qui, eux, en ont (« graines relais »).

**Assemblage (`recommender.py`), pour chaque film saisi :**

1. *Filtre de style* : les 300 films les plus proches en style, avec un cosinus
   d'au moins 0,15. Un film qui ne ressemble à aucun de tes films ne peut pas sortir.
2. *Note* (percentiles parmi les films retenus) : 55 % collaboratif, 30 % style,
   10 % note moyenne, 5 % même réalisateur / scénariste / acteurs, moins une
   pénalité d'époque au-delà de 10 ans d'écart.
3. *Plusieurs films saisis* : chaque film proposé garde la note de la graine qui lui
   va le mieux, plus un bonus s'il est retenu par d'autres graines ; on alterne
   ensuite les graines pour que chacune soit représentée.
4. *Connus et découvertes* : au moins 50 % de films connus (10 % les plus notés du
   catalogue) et au moins 30 % de découvertes, signalées par une pastille.

Chaque résultat indique le film saisi qui l'a amené et les étiquettes de style en
commun. Les poids sont des constantes en tête de `recommender.py`.

## Mesurer la qualité

`python -m watchthis.build eval` prend des utilisateurs MovieLens mis de côté
(jamais vus par l'ALS), utilise 1 à 3 de leurs films aimés comme graines et mesure,
sur les 24 films proposés : le rappel (part de leurs autres films aimés retrouvés),
la ressemblance de style moyenne avec la graine la plus proche, la part de films
« hors sujet » (sous le seuil de style) et la part de découvertes. Repères :
collaboratif seul, style seul, popularité seule. Résultats dans
`data/model/metrics.json`. Le rappel récompense ce que les gens ont aussi aimé,
pas la ressemblance : le collaboratif seul peut avoir un meilleur rappel tout en
proposant des films sans rapport.

## Structure

```
watchthis/
  build.py            # CLI de construction
  app.py              # serveur FastAPI + API (/api/search, /api/recommend)
  recommender.py      # filtre de style, classement, connus/découvertes
  evaluate.py         # vérification sur des utilisateurs mis de côté
  embed.py search.py text.py synthetic.py
  data/movielens.py data/tmdb.py data/genome.py
  sources/style.py sources/collaborative.py
  static/             # page unique (HTML/CSS/JS sans framework)
tests/                # pytest, sur données synthétiques
```

`pytest` lance la suite (≈ 3 s, sans réseau).

Données : [MovieLens](https://grouplens.org/datasets/movielens/) (GroupLens) et
[TMDB](https://www.themoviedb.org). Ce produit utilise l'API TMDB mais n'est ni
approuvé ni certifié par TMDB.
