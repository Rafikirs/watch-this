# watch-this

Un petit site **local** de recommandation de films. Tu décris ce que tu cherches
(« un film court et drôle, pas de comédie romantique »), tu ajoutes si tu veux
des films aimés dans la même veine (un nouvel encadré apparaît après chaque film),
et le site te propose une sélection.

Aucun LLM, aucun service payant : tout tourne sur ta machine.

## Démarrage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Facultatif mais fortement conseillé : clé gratuite sur https://www.themoviedb.org/settings/api
cp .env.example .env           # puis colle ta clé dans .env (ce fichier n'est jamais versionné)

python -m watchthis.build all  # télécharge MovieLens, enrichit, entraîne tout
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
| `build ranker` | ne refaire qu'une étape (`catalog`, `embed`, `keywords`, `als`, `graph`, `ranker`) |

La clé TMDB est lue dans le fichier `.env` à la racine du projet (ou dans la
variable d'environnement `TMDB_API_KEY`, qui est prioritaire). Ne la mets jamais
dans un fichier suivi par git.

Tout est écrit dans `data/` (ignoré par git). Les réponses TMDB sont mises en cache :
relancer ne retélécharge que ce qui manque.

**Films récents et films hors catalogue.** MovieLens s'arrête à sa date de
publication (2018 pour `small`, fin 2023 pour `32m`). Avec une clé TMDB, le build
ajoute les films TMDB les plus votés sortis depuis (option `--tmdb-extra`). Ils
sont recommandables via les sources A et C, mais pas via B, puisque personne ne
les a notés sur MovieLens. Dans les encadrés « film aimé », la recherche
interroge aussi TMDB : **n'importe quel film** peut être saisi. S'il n'est pas
dans le catalogue, il est ajouté à la volée comme film saisi : son synopsis est
encodé pour A et ses réalisateur, acteurs et mots-clés le relient au graphe pour C.

**Sans clé TMDB**, le site fonctionne en mode dégradé : pas de synopsis, d'affiches,
de durée, de langue ni de casting. Les embeddings se basent alors sur le titre, les
genres et les tags MovieLens, le graphe sur les tags seuls, et les filtres de durée
et de langue sont ignorés.

## Comment ça marche

```
description ──► analyse par règles ──► filtres stricts (durée, époque, langue, genres voulus/exclus)
                                   └─► texte d'intention ─┐
films saisis ─────────────────────────────────────────────┤
                                                          ▼
   A. embeddings   K. mots-clés   B. ALS collaboratif   C. graphe (PageRank perso.)
    (~150 films)   (~150 films)     (~150 films)          (~150 films)
                \          \            |              /
                          fusion RRF (~300 candidats)
                                    │
                           LightGBM (lambdarank)
                                    │
          reclasseur croisé local (30 premiers, si description)
                                    │
                    mélange connus / découvertes
                                    │
                               top 24 affiché
```

- **Analyse de la description (sans LLM)** — `watchthis/query.py`. Règles en
  français et en anglais : durée (« court », « moins de 1h45 », « plus de 2h »),
  époque (« années 80 », « récent », « avant 1990 », « entre 1995 et 2005 »), langue
  (« coréen », « pas américain »), genres demandés et genres exclus avec gestion
  des négations (« pas de », « sans », « ni »), et mots d'ambiance (« drôle »,
  « flippant », « haletant ») qui deviennent des indices : tant qu'au moins 50 films
  conviennent, on reste dans les genres qu'ils évoquent. Les filtres compris sont
  affichés au-dessus des résultats. Le texte envoyé aux embeddings garde les accents
  de la saisie (« hantée », pas « hantee »).
- **Source K, mots-clés** — `sources/keywords.py`. Les ~17 000 mots-clés TMDB et
  tags MovieLens sont encodés une fois par le même modèle ; les expressions de la
  description sont rapprochées des mots-clés qui veulent dire la même chose, même
  en anglais (« maison hantée » ≈ « haunted house »), puis chaque film est noté
  par ses mots-clés reconnus, pondérés par leur rareté. Bien plus précis que les
  embeddings de synopsis pour une description courte.
- **Source A, embeddings sémantiques** — `sources/semantic.py`. Modèle multilingue
  open source `paraphrase-multilingual-MiniLM-L12-v2` exécuté en local via
  `fastembed` (ONNX, ni PyTorch ni GPU). Chaque film est encodé à partir de son
  titre, ses genres, son synopsis et ses mots-clés. La requête = la description,
  complétée par la moyenne des films saisis. Recherche par produit scalaire numpy
  (instantané à cette taille ; FAISS ou pgvector deviendraient utiles au-delà de
  quelques centaines de milliers de films).
- **Source B, filtrage collaboratif ALS** — `sources/collaborative.py`. ALS implicite
  (`implicit`) sur les notes MovieLens ≥ 3,5, avec une confiance qui croît avec la
  note. Les films saisis forment un nouvel utilisateur dont le vecteur est calculé
  par *fold-in* (un pas de moindres carrés), sans réentraîner. Les scores sont
  divisés par ‖vecteur du film‖^0,5 : sans cette correction, les films très notés
  occupaient 99 % du top 20 de B.
- **Source C, voisins dans le graphe** — `sources/graph.py`. Graphe films ↔
  entités (réalisateur·rices, scénaristes, premiers rôles, mots-clés, tags,
  collection), pondéré par rareté (IDF). Marche aléatoire avec retour aux films
  saisis (PageRank personnalisé). Les films saisis les plus proches de la
  description pèsent davantage.
- **Fusion** — Reciprocal Rank Fusion des trois listes, plus un petit filet de
  films très bien notés qui respectent les filtres (utile quand la description
  est seule).
- **Classement LightGBM** — `train_ranker.py`. ~24 variables par candidat : scores
  et rangs de chaque source, nombre de sources qui le proposent, similarité avec
  la description et avec les films saisis, genres en commun, même réalisateur,
  acteurs partagés, note bayésienne, popularité, année, durée…
  Il est entraîné sans étiquetage manuel, sur des **requêtes simulées** : pour des
  utilisateurs MovieLens mis de côté (exclus de l'ALS), on prend un « thème » dans
  leurs films aimés, quelques films comme saisie, et une description générée à
  partir des genres et mots-clés du thème, passée par le même analyseur. La cible
  est de retrouver les autres films du thème. Un film pertinent peu connu compte
  davantage qu'un classique (option `--debias`, de 0 à 1), sinon le classeur
  n'apprend que la popularité. Les utilisateurs mis de côté sont répartis en trois
  groupes disjoints : entraînement, validation (arrêt anticipé), test (scores publiés).
- **Profil des films saisis** — `recommender._seed_profile`. Le classeur n'a jamais
  vu de film saisi récent (MovieLens s'arrête en 2023) : on pénalise les films dont
  l'époque est à plus de 10 ans de celle des films saisis, et ceux sans genre commun
  avec eux (`ERA_WEIGHT`, `GENRE_WEIGHT`). Ignoré si la description fixe une époque.
- **Reclasseur croisé** — `rerank.py`. Un modèle local (ONNX via `fastembed`,
  téléchargé au premier lancement) lit la description et la fiche de chacun des
  30 premiers films ensemble et note leur adéquation ; ce score est combiné à
  celui de LightGBM. Ce n'est pas un LLM génératif. Modèle par défaut :
  `jinaai/jina-reranker-v2-base-multilingual` (1,1 Go, licence CC BY-NC 4.0, usage
  non commercial), compter environ 2 s de plus par recherche. `WATCHTHIS_RERANKER=off`
  le désactive, `WATCHTHIS_RERANKER=<modèle>` en choisit un autre.
- **Mélange connus / découvertes** — `recommender.mix_known`. Les résultats suivent
  l'ordre du classeur, en garantissant au moins 30 % de « découvertes » (films hors
  des 10 % les plus notés) et au moins 50 % de films connus. Réglable par
  `MIN_DISCOVERIES` et `MIN_KNOWN` dans `recommender.py`.

## Mesurer la qualité

Le build écrit dans `data/model/metrics.json` les scores sur des requêtes simulées de
test : nDCG@10 et précision@10 avec intervalle de confiance à 95 %, nDCG@10 sur les
seuls films peu connus, part de découvertes dans le top 10 et rappel des candidats
(part des bonnes réponses présentes parmi les 300 candidats, le plafond du système),
comparés à deux repères, « aléatoire » et « popularité seule ». Ces requêtes
récompensent ce qu'un utilisateur MovieLens a vu, donc la popularité : un score
plus haut n'est pas forcément un site plus utile.

Les petites pastilles A / B / C / K sur chaque résultat indiquent quelles sources l'ont
proposé, la pastille « découverte » signale un film moins connu.

## Structure

```
watchthis/
  build.py            # CLI de construction
  app.py              # serveur FastAPI + API (/api/search, /api/recommend)
  query.py            # analyse de la description
  recommender.py      # candidats, variables, classement
  train_ranker.py     # requêtes simulées + LightGBM + évaluation
  embed.py search.py text.py synthetic.py
  data/movielens.py data/tmdb.py
  sources/semantic.py sources/collaborative.py sources/graph.py
  static/             # page unique (HTML/CSS/JS sans framework)
tests/                # pytest, sur données synthétiques
```

`pytest` lance la suite (≈ 3 s, sans réseau).

Données : [MovieLens](https://grouplens.org/datasets/movielens/) (GroupLens) et
[TMDB](https://www.themoviedb.org). Ce produit utilise l'API TMDB mais n'est ni
approuvé ni certifié par TMDB.
