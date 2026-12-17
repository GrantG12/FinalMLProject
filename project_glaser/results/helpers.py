"""Features, models and scoring for process_notebook.ipynb.

Paths assume the working directory is the project_glaser folder.
"""
import itertools
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, log_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

RNG = 42
M3_FEATS = ["rush_att", "rush_success", "rush_epa_pp", "pass_att", "pass_success", "pass_epa_pp",
            "rush_success_vs_avg", "rush_share", "ht_diff", "is_home"]
OPP_FEATS = ["opp_pass_epa_pp", "opp_rush_epa_pp"]
STRENGTH_FEATS = ["prior_win_rate", "prior_ht_diff", "opp_prior_win_rate", "opp_prior_ht_diff",
                  "prior_pass_epa", "prior_rush_epa", "prior_opp_pass_epa"]
FEATURE_SETS = {
    "Milestone 3": M3_FEATS,
    "+ opponent": M3_FEATS + OPP_FEATS,
    "+ strength": M3_FEATS + STRENGTH_FEATS,
    "+ both": M3_FEATS + OPP_FEATS + STRENGTH_FEATS,
}


def load(path="data/clean/team_game_features.csv"):
    """Read the clean table and add opponent and pregame features (past games only)."""
    tg = pd.read_csv(path).sort_values(["team", "season", "week"]).reset_index(drop=True)
    tg["opp"] = np.where(tg.team == tg.home_team, tg.away_team, tg.home_team)
    tg["rush_share"] = tg.rush_att / (tg.rush_att + tg.pass_att)

    def prior(col):
        return tg.groupby(["team", "season"])[col].transform(lambda s: s.shift(1).expanding().mean())

    tg["rush_success_vs_avg"] = (tg.rush_success - prior("rush_success")).fillna(0)
    other = ["rush_epa_pp", "pass_epa_pp", "rush_success", "pass_success"]
    opp = tg[["game_id", "team"] + other].rename(
        columns={"team": "opp", **{c: "opp_" + c for c in other}})
    tg = tg.merge(opp, on=["game_id", "opp"], validate="one_to_one")
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)
    tg["prior_win_rate"] = prior("win").fillna(0.5)
    for new, col in [("prior_ht_diff", "ht_diff"), ("prior_pass_epa", "pass_epa_pp"),
                     ("prior_rush_epa", "rush_epa_pp"), ("prior_opp_pass_epa", "opp_pass_epa_pp")]:
        tg[new] = prior(col).fillna(0)
    opp = tg[["game_id", "team", "prior_win_rate", "prior_ht_diff"]].rename(columns={
        "team": "opp", "prior_win_rate": "opp_prior_win_rate", "prior_ht_diff": "opp_prior_ht_diff"})
    tg = tg.merge(opp, on=["game_id", "opp"], validate="one_to_one")
    return tg.sort_values(["game_id", "is_home"]).reset_index(drop=True)


def make_model(kind, cols, **params):
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **params))
    if kind == "spline":
        # cubic spline on the halftime margin, straight-line terms for everything else
        parts = [("spline", SplineTransformer(n_knots=params.get("n_knots", 5), degree=3,
                                              knots="quantile", extrapolation="linear"), ["ht_diff"])]
        rest = [c for c in cols if c != "ht_diff"]
        if rest:
            parts.append(("rest", StandardScaler(), rest))
        return make_pipeline(ColumnTransformer(parts),
                             LogisticRegression(max_iter=5000, C=params.get("C", 1.0)))
    if kind == "gbc":
        return GradientBoostingClassifier(random_state=RNG, **params)
    if kind == "hgb":
        return HistGradientBoostingClassifier(random_state=RNG, **params)
    if kind == "rf":
        return RandomForestClassifier(random_state=RNG, n_estimators=300, n_jobs=-1, **params)
    if kind == "xgb":
        return XGBClassifier(random_state=RNG, eval_metric="logloss", n_jobs=1, **params)
    raise ValueError(kind)


def walk_forward(tg, kind, cols, seasons, calibrate=None, **params):
    """Train on every season before S, predict season S. Returns out-of-sample probabilities."""
    out = []
    for s in seasons:
        train, test = tg[tg.season < s], tg[tg.season == s]
        model = make_model(kind, cols, **params)
        if calibrate:
            # calibration folds are whole seasons, so a game never splits across folds
            years = sorted(train.season.unique())
            folds = [(np.flatnonzero(train.season.values % 3 != k),
                      np.flatnonzero(train.season.values % 3 == k)) for k in range(3)]
            model = CalibratedClassifierCV(model, method=calibrate, cv=folds)
        model.fit(train[cols], train.win)
        out.append(pd.Series(model.predict_proba(test[cols])[:, 1], index=test.index))
    return pd.concat(out)


def grid(**options):
    return [dict(zip(options, v)) for v in itertools.product(*options.values())]


def fold_logloss(tg, p):
    d = tg.loc[p.index]
    return float(np.mean([log_loss(d.win[d.season == s], p[d.season == s]) for s in d.season.unique()]))


def scores(y, p, thr=0.5):
    pred = (np.asarray(p) >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p)}


def row_loss(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def game_bootstrap(game_ids, values, n=2000, groups=None):
    """95% interval for a mean, resampling whole games.

    With `groups` (True/False per row) it returns mean(True rows) - mean(False rows).
    """
    rng = np.random.default_rng(RNG)
    df = pd.DataFrame({"g": np.asarray(game_ids), "v": np.asarray(values)})
    df["k"] = True if groups is None else np.asarray(groups)
    s = df.groupby(["g", "k"]).v.agg(["sum", "size"]).unstack(fill_value=0)
    cols = [True] if groups is None else [True, False]
    tot = np.column_stack([s["sum"].get(k, pd.Series(0, index=s.index)) for k in cols])
    num = np.column_stack([s["size"].get(k, pd.Series(0, index=s.index)) for k in cols])
    idx = rng.integers(0, len(s), (n, len(s)))
    means = tot[idx].sum(1) / num[idx].sum(1)
    draws = means[:, 0] if groups is None else means[:, 0] - means[:, 1]
    return np.percentile(draws, [2.5, 97.5])


def cached(name, compute):
    """Run compute() once and keep the answer in results/cache/<name>.pkl.

    Tuning and walk-forward scoring take a few minutes. Delete results/cache to recompute everything.
    """
    path = f"results/cache/{name}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    value = compute()
    os.makedirs("results/cache", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(value, f)
    return value
