"""Entraînement du classeur LightGBM sur des requêtes simulées à partir de MovieLens.

Pas de LLM ni d'étiquetage manuel : pour un utilisateur MovieLens mis de côté
(absent de l'entraînement ALS), on choisit un « thème » dans ses films aimés
(films proches d'un film tiré au hasard), on en prend quelques-uns comme films
saisis, et on rédige une description à partir des genres et mots-clés communs du
thème (parfois avec une contrainte de durée ou d'époque). La description passe
par le même analyseur que sur le site. Étiquettes : 2 = autre film du thème,
0 = le reste. Les autres films aimés par l'utilisateur, mais hors du thème, ne
comptent pas : sur MovieLens ce sont surtout les grands classiques (tout le
monde aime Pulp Fiction), et les récompenser apprenait au classeur à les
proposer quel que soit le film saisi.
"""
from __future__ import annotations

import json
import pickle
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from . import config
from .query import parse
from .recommender import FEATURES, Recommender
from .text import GENRE_LABELS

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
        words += list(rng.permutation(top_kw))[: rng.integers(1, 4)]
    desc = "un film " + ", ".join(words) if words else ""
    rt = cat.runtime.to_numpy()[theme]
    rt = rt[np.isfinite(rt)]
    if len(rt) and rng.random() < 0.25:
        desc += f", moins de {int(np.ceil(np.percentile(rt, 80) / 10) * 10)} minutes"
    yrs = cat.year.to_numpy()[theme]
    yrs = yrs[np.isfinite(yrs)]
    if len(yrs) and rng.random() < 0.2:
        dec = Counter((yrs // 10 * 10).astype(int)).most_common(1)[0]
        if dec[1] >= len(theme) / 2:
            desc += f", des années {dec[0]}"
    return desc


def simulate(rec: Recommender, ratings: pd.DataFrame, users: np.ndarray, n_queries: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    r = ratings[ratings.user_id.isin(users)]
    r = r.assign(idx=r.movie_id.map(rec.id_to_idx)).dropna(subset=["idx"])
    by_user = {u: g for u, g in r.groupby("user_id")}
    eligible = [u for u, g in by_user.items() if (g.rating >= 4).sum() >= 5]
    if not eligible:
        raise SystemExit("Pas assez d'utilisateurs mis de côté pour entraîner le classeur.")
    Xs, ys, groups, qids = [], [], [], []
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
        cand = rec.candidates(c, [int(s) for s in seeds], rec.encode_query(c), use_collab=rng.random() > 0.25)
        if not len(cand.idx):
            continue
        label = np.zeros(len(cand.idx))
        label[np.isin(cand.idx, theme)] = 2
        if label.max() == 0:
            continue
        Xs.append(cand.X)
        ys.append(label)
        groups.append(len(cand.idx))
        qids.append(np.full(len(cand.idx), q))
        q += 1
        if q % 200 == 0:
            print(f"\r  requêtes simulées : {q}/{n_queries}", end="", flush=True)
    print()
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.array(groups), np.concatenate(qids)


def _ndcg_at(scores, y, k=10):
    order = np.argsort(-scores, kind="stable")[:k]
    gains = (2 ** y[order] - 1) / np.log2(np.arange(2, len(order) + 2))
    ideal = np.sort(y)[::-1][:k]
    idcg = ((2 ** ideal - 1) / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return gains.sum() / idcg if idcg > 0 else 0.0


def _evaluate(X: pd.DataFrame, y, qid, scorers: dict) -> dict:
    out = {}
    for name, fn in scorers.items():
        s_all = fn(X)
        nd, hit = [], []
        for q in np.unique(qid):
            m = qid == q
            nd.append(_ndcg_at(s_all[m], y[m]))
            top = np.argsort(-s_all[m], kind="stable")[:10]
            hit.append(float((y[m][top] > 0).mean()))
        out[name] = {"ndcg@10": round(float(np.mean(nd)), 4), "precision@10": round(float(np.mean(hit)), 4)}
    return out


def _clear_rankers():
    for p in (config.RANKER_PATH, config.RANKER_FALLBACK_PATH):
        p.unlink(missing_ok=True)


def _fit_lightgbm(X, y, groups, tr, te, cut, seed):
    """API native de LightGBM (lgb.train) : ne dépend pas de scikit-learn."""
    import lightgbm as lgb

    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 40, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.8, "label_gain": [0, 1, 3], "verbose": -1, "seed": seed,
    }
    warnings.filterwarnings("ignore", category=Warning, module="lightgbm")
    dtr = lgb.Dataset(X[tr].to_numpy(np.float64), y[tr], group=groups[:cut], feature_name=FEATURES)
    dte = lgb.Dataset(X[te].to_numpy(np.float64), y[te], group=groups[cut:], reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dte],
                        callbacks=[lgb.early_stopping(40, verbose=False)])
    gain = booster.feature_importance("gain").round(1).tolist()
    _clear_rankers()
    booster.save_model(str(config.RANKER_PATH))
    return (lambda d: booster.predict(d.to_numpy(np.float64))), gain, "LightGBM"


def _fit_sklearn(X, y, tr, seed):
    """Repli si LightGBM ne se charge pas : gradient boosting de scikit-learn (point par point)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.inspection import permutation_importance

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, early_stopping=True, random_state=seed)
    model.fit(X[tr].to_numpy(), y[tr])
    sub = X[tr].sample(min(20000, int(tr.sum())), random_state=seed)
    imp = permutation_importance(model, sub.to_numpy(), y[sub.index.to_numpy()], n_repeats=2, random_state=seed)
    _clear_rankers()
    with open(config.RANKER_FALLBACK_PATH, "wb") as f:
        pickle.dump(model, f)
    return (lambda d: model.predict(d.to_numpy())), imp.importances_mean.round(4).tolist(), "Gradient boosting (sklearn)"


def _fit_numpy(X, y, tr, seed):
    """Dernier recours, sans aucune extension compilée hors numpy : régression logistique."""
    from .linear import LinearRanker

    model = LinearRanker().fit(X[tr].to_numpy(np.float64), (y[tr] > 0).astype(float), seed=seed)
    _clear_rankers()
    with open(config.RANKER_FALLBACK_PATH, "wb") as f:
        pickle.dump(model, f)
    return (lambda d: model.predict(d.to_numpy(np.float64))), np.abs(model.w).round(4).tolist(), "Régression logistique (numpy)"


def train(rec: Recommender, ratings: pd.DataFrame, users: np.ndarray, n_queries: int = 3000, seed: int = 0) -> dict:
    print(f"Simulation de {n_queries} requêtes pour entraîner le classeur …")
    X, y, groups, qid = simulate(rec, ratings, users, n_queries, seed)
    nq = len(groups)
    cut = int(nq * 0.8)
    tr, te = qid < cut, qid >= cut
    # Chaque bibliothèque compilée peut être absente ou bloquée (Windows Smart App
    # Control) : on essaie la meilleure, puis on se replie.
    attempts = [
        ("LightGBM", lambda: _fit_lightgbm(X, y, groups, tr, te, cut, seed)),
        ("scikit-learn", lambda: _fit_sklearn(X, y, tr, seed)),
        ("numpy", lambda: _fit_numpy(X, y, tr, seed)),
    ]
    for i, (label, fit) in enumerate(attempts):
        try:
            predict, gain, name = fit()
            break
        except Exception as e:  # ImportError, OSError (DLL bloquée), LightGBMError…
            if i == len(attempts) - 1:
                raise
            print(f"  {label} indisponible ({type(e).__name__}: {str(e)[:120]}) : repli sur {attempts[i + 1][0]}.")

    neg = lambda col: (lambda d: -d[col].fillna(99).to_numpy())  # noqa: E731
    metrics = _evaluate(X[te], y[te], qid[te], {
        "A seule (embeddings)": neg("a_rank"),
        "B seule (ALS)": neg("b_rank"),
        "C seule (graphe)": neg("c_rank"),
        "Fusion RRF": lambda d: d["rrf"].to_numpy(),
        name: predict,
    })
    imp = dict(sorted(zip(FEATURES, gain), key=lambda kv: -kv[1]))
    report = {"queries": int(nq), "test_queries": int(nq - cut), "model": name,
              "metrics": metrics, "feature_importance": imp}
    config.METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report
