"""Train and compare regressors with grouped cross-validation (no UPC in both train and test).

Target: log(price / median_of_other_stores). Predicting the ratio to the baseline means a model can only add value
by learning systematic store/brand/category/pack effects on top of the baseline - it cannot just memorise prices.
"""
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config
from src.evaluate_model import metrics, sufficiency
from src.features import CAT_COLS, FEATURES, NUM_COLS

log = logging.getLogger(__name__)


def _pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3,
                                                sparse_output=False))]), CAT_COLS),
    ])
    return Pipeline([("pre", pre), ("model", estimator)])


def model_zoo(seed: int) -> dict:
    zoo = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1),
    }
    try:
        from xgboost import XGBRegressor
        zoo["xgboost"] = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, random_state=seed, verbosity=0)
    except ImportError:
        log.warning("xgboost not installed - using scikit-learn HistGradientBoosting as the boosted-tree stand-in")
        zoo["gradient_boosting_fallback"] = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05,
                                                                          max_iter=200, random_state=seed)
    return zoo


def _to_price(loo_median, pred_log):
    return np.asarray(loo_median) * np.exp(np.clip(pred_log, -1.0, 1.0))


def train_and_evaluate(tbl: pd.DataFrame, seed: int = None) -> dict:
    seed = config.RANDOM_SEED if seed is None else seed
    n_upcs, n_rows = (tbl["upc"].nunique(), len(tbl)) if len(tbl) else (0, 0)
    suff = sufficiency(n_upcs, n_rows)
    result = {"n_products": n_upcs, "n_rows": n_rows, "sufficiency": suff, "baseline": None, "models": {},
              "chosen": "baseline_median_other_stores", "fitted": None, "cv_mae_pct": None}
    if n_rows < 10 or n_upcs < 4:
        result["note"] = "Too few rows to cross-validate any model."
        return result

    actual = tbl["price"].to_numpy()
    base = tbl["loo_median"].to_numpy()
    result["baseline"] = metrics(actual, base)
    X, y = tbl[FEATURES], tbl["y_log_ratio"].to_numpy()
    folds = GroupKFold(n_splits=min(config.CV_FOLDS, n_upcs))
    for name, est in model_zoo(seed).items():
        pred_log = np.zeros(len(tbl))
        for tr, te in folds.split(X, y, groups=tbl["upc"]):
            pipe = _pipeline(est).fit(X.iloc[tr], y[tr])
            pred_log[te] = pipe.predict(X.iloc[te])
        m = metrics(actual, _to_price(base, pred_log))
        m["mae_improvement_vs_baseline_pct"] = 100 * (result["baseline"]["mae"] - m["mae"]) / result["baseline"]["mae"]
        result["models"][name] = m

    best = min(result["models"], key=lambda k: result["models"][k]["mae"])
    result["best_model_by_cv_mae"] = best
    gain = result["models"][best]["mae_improvement_vs_baseline_pct"] / 100
    if suff["enough_data"] and gain >= config.MIN_IMPROVEMENT_OVER_BASELINE:
        result["chosen"] = best
        result["fitted"] = _pipeline(model_zoo(seed)[best]).fit(X, y)
        result["cv_mae_pct"] = result["models"][best]["mape_pct"]
        result["decision"] = f"{best} beats the baseline MAE by {gain:.1%} in grouped CV -> used for reference prices."
    else:
        why = "insufficient data" if not suff["enough_data"] else f"best model improves MAE by only {gain:.1%}"
        result["decision"] = f"Baseline (median of other stores) used: {why}."
    log.info(result["decision"])
    return result
