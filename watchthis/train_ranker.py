"""Entraînement du classeur LightGBM sur des requêtes simulées à partir de MovieLens.

Pas de LLM ni d'étiquetage manuel : pour un utilisateur MovieLens mis de côté
(absent de l'entraînement ALS), on choisit un « thème » dans ses films aimés
(films proches d'un film tiré au hasard), on en prend quelques-uns comme films
saisis, et on rédige une description à partir des genres et mots-clés communs du
thème (parfois avec une contrainte de durée ou d'époque). La description passe
par le même analyseur que sur le site. Étiquettes : autre film du thème = pertinent
(2 s'il est peu connu, 1 s'il fait partie des films les plus notés, voir
`train_labels`), 0 = le reste. Les autres films aimés par l'utilisateur, mais hors du thème, ne
comptent pas : sur MovieLens ce sont surtout les grands classiques (tout le
monde aime Pulp Fiction), et les récompenser apprenait au classeur à les
proposer quel que soit le film saisi.

Les utilisateurs mis de côté sont répartis en trois groupes disjoints :
entraînement, validation (arrêt anticipé) et test (scores publiés seulement).
"""
from __future__ import annotations

import json
import pickle
import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .query import parse
from .recommender import FEATURES, Recommender
from .text import GENRE_LABELS

NEGATABLE = ["action", "animation", "aventure", "comedie", "crime", "documentaire", "drame", "fantastique",
             "horreur", "musical", "mystere", "romance", "sf", "thriller", "western"]
B_COLS = ["b_score", "b_z", "b_rank"]

SOFT_WORD = {
    "comedie": "drôle", "horreur": "flippant", "thriller": "haletant", "sf": "futuriste",
    "romance": "romantique", "drame": "émouvant", "aventure": "épique", "fantastique": "magique",
    "crime": "enquête", "mystere": "enquête", "action": "explosions",
}


def _describe_theme(rec: Recommender, theme: list[int], rng) -> str:
    cat = rec.cat
    g = Counter(x for i in theme for x in cat.genres[i])
    common = [k for k, v in g.most_common() if v >= len(theme) / 2 and k in GENRE_LABELS]
    kw = Counter(x for i in theme for x in list(cat.keywords[i]) + list(cat.tags[i]))
    top_kw = [k for k, _ in kw.most_common(8)]
    words = []
    if common:
        for gname in list(rng.permutation(common))[: rng.integers(1, 3)]:
            if rng.random() < 0.5 and gname in SOFT_WORD:
                words.append(SOFT_WORD[gname])
            else:
                words.append(GENRE_LABELS[gname].lower())
    if top_kw:
        for k in list(rng.permutation(top_kw))[: rng.integers(1, 4)]:
            # Personne n'écrit les mots-clés TMDB tels quels : on prend souvent un voisin
            # (« haunted house » → « spooky house »), pour ne pas surestimer la source K.
            near = rec.keywords.neighbours(k) if rec.keywords is not None and rng.random() < 0.6 else []
            words.append(near[rng.integers(len(near))] if near else k)
    desc = "un film " + ", ".join(words) if words else ""
    rt = cat.runtime.to_numpy()[theme]
    rt = rt[np.isfinite(rt)]
    if len(rt) and rng.random() < 0.25:
        desc += f", moins de {int(np.ceil(np.percentile(rt, 80) / 10) * 10)} minutes"
    if rng.random() < 0.2:  # une exclusion, comme « pas de comédie »
        absent = sorted(set(NEGATABLE) - {x for i in theme for x in cat.genres[i]})
        if absent:
            desc += f", pas de {GENRE_LABELS[absent[rng.integers(len(absent))]].lower()}"
    yrs = cat.year.to_numpy()[theme]
    yrs = yrs[np.isfinite(yrs)]
    if len(yrs) and rng.random() < 0.2:
        dec = Counter((yrs // 10 * 10).astype(int)).most_common(1)[0]
        if dec[1] >= len(theme) / 2:
            desc += f", des années {dec[0]}"
    return desc


@dataclass
class Simulated:
    """Requêtes simulées : une ligne par (requête, candidat)."""
    X: pd.DataFrame
    y: np.ndarray            # 1 = film du thème (pertinent), 0 = le reste
    groups: np.ndarray       # nombre de candidats par requête
    qid: np.ndarray          # numéro de requête de chaque ligne
    known: np.ndarray        # film « connu » (très noté) ?
    recall: np.ndarray       # par requête : part des films du thème présents parmi les candidats


def simulate(rec: Recommender, ratings: pd.DataFrame, users: np.ndarray, n_queries: int, seed: int = 0,
             verbose: bool = True) -> Simulated:
    rng = np.random.default_rng(seed)
    r = ratings[ratings.user_id.isin(users)]
    r = r.assign(idx=r.movie_id.map(rec.id_to_idx)).dropna(subset=["idx"])
    by_user = {u: g for u, g in r.groupby("user_id")}
    eligible = [u for u, g in by_user.items() if (g.rating >= 4).sum() >= 5]
    if not eligible:
        raise SystemExit("Pas assez d'utilisateurs mis de côté pour entraîner le classeur.")
    Xs, ys, groups, qids, known, recall = [], [], [], [], [], []
    q = 0
    tries = 0
    while q < n_queries and tries < n_queries * 5:
        tries += 1
        g = by_user[eligible[rng.integers(len(eligible))]]
        liked = g.idx[g.rating >= 4].astype(int).to_numpy()
        t = liked[rng.integers(len(liked))]
        sims = rec.emb[liked] @ rec.emb[t]
        theme = liked[np.argsort(-sims)[: min(12, len(liked))]]
        n_seeds = min(rng.choice([0, 1, 2, 3, 4], p=[0.1, 0.3, 0.25, 0.2, 0.15]), len(theme) - 1)
        seeds = list(rng.choice(theme, size=n_seeds, replace=False)) if n_seeds else []
        desc = _describe_theme(rec, list(theme), rng) if rng.random() < 0.8 or not seeds else ""
        if not desc and not seeds:
            continue
        c = parse(desc)
        # 25 % des requêtes sans ALS : imite les films saisis via TMDB, inconnus de MovieLens
        # Films récents (ajoutés depuis TMDB) : l'ALS ne les connaît pas. Dans 25 % des
        # requêtes, un tiers des films est rendu inconnu de B, bons comme mauvais, pour que
        # le classeur n'apprenne pas qu'« absent de B » veut dire « mauvais film ».
        hide_b = rng.random(len(rec.cat)) < 0.33 if rng.random() < 0.25 else None
        cand = rec.candidates(c, [int(s) for s in seeds], rec.encode_query(c), use_collab=rng.random() > 0.25,
                              hide_b=hide_b)
        if not len(cand.idx):
            continue
        label = np.isin(cand.idx, theme).astype(float)
        if label.max() == 0:
            continue
        Xs.append(cand.X)
        ys.append(label)
        groups.append(len(cand.idx))
        qids.append(np.full(len(cand.idx), q))
        known.append(rec.known[cand.idx])
        recall.append(label.sum() / max(len(theme) - len(seeds), 1))
        q += 1
        if verbose and q % 200 == 0:
            print(f"\r  requêtes simulées : {q}/{n_queries}", end="", flush=True)
    if verbose:
        print()
    return Simulated(pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.array(groups),
                     np.concatenate(qids), np.concatenate(known), np.array(recall))


def train_labels(y: np.ndarray, known: np.ndarray, debias: float) -> np.ndarray:
    """Étiquettes d'entraînement : un film pertinent peu connu vaut plus qu'un classique.

    Sur MovieLens, tout le monde a vu et aimé les grands classiques : les retrouver
    ne prouve presque rien. Avec `debias` > 0, un film pertinent « découverte »
    reçoit l'étiquette 2 au lieu de 1 (gain LightGBM plus élevé), ce qui freine
    l'apprentissage de la seule popularité sans l'interdire.
    """
    lab = y.astype(int)
    if debias > 0:
        lab = np.where((y > 0) & ~known, 2, lab)
    return lab


def _ndcg_at(scores, y, k=10):
    order = np.argsort(-scores, kind="stable")[:k]
    gains = (2 ** y[order] - 1) / np.log2(np.arange(2, len(order) + 2))
    ideal = np.sort(y)[::-1][:k]
    idcg = ((2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return gains.sum() / idcg if idcg > 0 else 0.0


def _ci(values: np.ndarray, rng, n_boot: int = 1000) -> list[float]:
    """Intervalle de confiance à 95 % de la moyenne, par bootstrap sur les requêtes."""
    if len(values) < 2:
        return [float(values.mean()), float(values.mean())] if len(values) else [0.0, 0.0]
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def evaluate(sim: Simulated, scorers: dict, seed: int = 0) -> dict:
    """Scores sur des requêtes de test.

    - ndcg@10 / precision@10 : retrouver les films du thème (connus ou non) ;
    - ndcg@10 découvertes : seuls les films du thème peu connus comptent comme pertinents
      (requêtes qui en ont au moins un parmi les candidats) ;
    - part de découvertes : proportion de films peu connus dans le top 10 proposé.
    """
    rng = np.random.default_rng(seed)
    bounds = np.r_[0, np.cumsum(sim.groups)]
    out = {}
    for name, fn in scorers.items():
        s_all = np.asarray(fn(sim.X), dtype=float)
        nd, prec, nd_disc, disc = [], [], [], []
        for a, b in zip(bounds[:-1], bounds[1:]):
            s, y, kn = s_all[a:b], sim.y[a:b], sim.known[a:b]
            nd.append(_ndcg_at(s, y))
            top = np.argsort(-s, kind="stable")[:10]
            prec.append(float((y[top] > 0).mean()))
            disc.append(float((~kn[top]).mean()))
            yd = ((y > 0) & ~kn).astype(float)
            if yd.any():
                nd_disc.append(_ndcg_at(s, yd))
        nd, nd_disc = np.array(nd), np.array(nd_disc)
        out[name] = {
            "ndcg@10": round(float(nd.mean()), 4),
            "ndcg@10 IC95": _ci(nd, rng),
            "precision@10": round(float(np.mean(prec)), 4),
            "ndcg@10 découvertes": round(float(nd_disc.mean()), 4) if len(nd_disc) else None,
            "part de découvertes (top 10)": round(float(np.mean(disc)), 3),
        }
    return out


def _clear_rankers():
    for p in (config.RANKER_PATH, config.RANKER_FALLBACK_PATH):
        p.unlink(missing_ok=True)


def _fit_lightgbm(tr: Simulated, ytr, va: Simulated, yva, seed, debias):
    """API native de LightGBM (lgb.train) : ne dépend pas de scikit-learn.

    L'arrêt anticipé se règle sur les requêtes de validation, jamais sur celles de test.
    """
    import lightgbm as lgb

    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 40, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.8, "label_gain": [0.0, 1.0, 1.0 + 2.0 * debias], "verbose": -1, "seed": seed,
    }
    warnings.filterwarnings("ignore", category=Warning, module="lightgbm")
    dtr = lgb.Dataset(tr.X.to_numpy(np.float64), ytr, group=tr.groups, feature_name=FEATURES)
    dva = lgb.Dataset(va.X.to_numpy(np.float64), yva, group=va.groups, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(40, verbose=False)])
    gain = booster.feature_importance("gain").round(1).tolist()
    _clear_rankers()
    booster.save_model(str(config.RANKER_PATH))
    return (lambda d: booster.predict(d.to_numpy(np.float64))), gain, "LightGBM"


def _fit_sklearn(tr: Simulated, ytr, seed):
    """Repli si LightGBM ne se charge pas : gradient boosting de scikit-learn (point par point)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, early_stopping=True, random_state=seed)
    X = tr.X.to_numpy()
    model.fit(X, ytr)
    rows = np.random.default_rng(seed).choice(len(X), min(20000, len(X)), replace=False)
    imp = permutation_importance(model, X[rows], ytr[rows], n_repeats=2, random_state=seed)
    _clear_rankers()
    with open(config.RANKER_FALLBACK_PATH, "wb") as f:
        pickle.dump(model, f)
    return (lambda d: model.predict(d.to_numpy())), imp.importances_mean.round(4).tolist(), "Gradient boosting (sklearn)"


def _fit_numpy(tr: Simulated, ytr, seed):
    """Dernier recours, sans aucune extension compilée hors numpy : régression logistique."""
    from .linear import LinearRanker

    model = LinearRanker().fit(tr.X.to_numpy(np.float64), (ytr > 0).astype(float), seed=seed)
    _clear_rankers()
    with open(config.RANKER_FALLBACK_PATH, "wb") as f:
        pickle.dump(model, f)
    return (lambda d: model.predict(d.to_numpy(np.float64))), np.abs(model.w).round(4).tolist(), "Régression logistique (numpy)"


def split_users(users: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    """Utilisateurs mis de côté répartis en entraînement / validation / test (70 / 15 / 15).

    Un même utilisateur n'apparaît que dans une seule partie : le test mesure bien
    des goûts que le classeur n'a jamais vus.
    """
    u = np.random.default_rng(seed).permutation(np.asarray(users))
    a, b = int(len(u) * 0.70), int(len(u) * 0.85)
    return {"train": u[:a], "val": u[a:b], "test": u[b:]}


def baselines(rec: Recommender) -> dict:
    neg = lambda col: (lambda d: -d[col].fillna(99).to_numpy())  # noqa: E731
    rng = np.random.default_rng(0)
    return {
        "Aléatoire (parmi les candidats)": lambda d: rng.random(len(d)),
        "Popularité seule": lambda d: d["log_n_ratings"].fillna(0).to_numpy(),
        "A seule (embeddings)": neg("a_rank"),
        "B seule (ALS)": neg("b_rank"),
        "C seule (graphe)": neg("c_rank"),
        "Fusion RRF": lambda d: d["rrf"].to_numpy(),
    }


def train(rec: Recommender, ratings: pd.DataFrame, users: np.ndarray, n_queries: int = 3000, seed: int = 0,
          debias: float = 1.0) -> dict:
    parts = split_users(users, seed)
    share = {"train": 0.70, "val": 0.15, "test": 0.15}
    sims = {}
    for k, seed_k in (("train", seed), ("val", seed + 1), ("test", seed + 2)):
        n_k = max(int(n_queries * share[k]), 30)
        print(f"Simulation de {n_k} requêtes ({k}) …")
        sims[k] = simulate(rec, ratings, parts[k], n_k, seed_k)
    tr, va, te = sims["train"], sims["val"], sims["test"]
    ytr, yva = train_labels(tr.y, tr.known, debias), train_labels(va.y, va.known, debias)
    # Chaque bibliothèque compilée peut être absente ou bloquée (Windows Smart App
    # Control) : on essaie la meilleure, puis on se replie.
    attempts = [
        ("LightGBM", lambda: _fit_lightgbm(tr, ytr, va, yva, seed, debias)),
        ("scikit-learn", lambda: _fit_sklearn(tr, ytr, seed)),
        ("numpy", lambda: _fit_numpy(tr, ytr, seed)),
    ]
    for i, (label, fit) in enumerate(attempts):
        try:
            predict, gain, name = fit()
            break
        except Exception as e:  # ImportError, OSError (DLL bloquée), LightGBMError…
            if i == len(attempts) - 1:
                raise
            print(f"  {label} indisponible ({type(e).__name__}: {str(e)[:120]}) : repli sur {attempts[i + 1][0]}.")

    metrics = evaluate(te, {**baselines(rec), name: predict}, seed)
    imp = dict(sorted(zip(FEATURES, gain), key=lambda kv: -kv[1]))
    report = {
        "queries": {k: int(len(v.groups)) for k, v in sims.items()},
        "model": name,
        "debias": debias,
        "candidate_recall": round(float(te.recall.mean()), 4),
        "metrics": metrics,
        "feature_importance": imp,
    }
    config.METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
