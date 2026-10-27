"""Metrics and the honest 'is there enough data?' verdict."""
import numpy as np

import config


def metrics(actual, predicted) -> dict:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    err = p - a
    ok = a > 0                                   # percentage error only defined for positive prices
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape_pct": float(np.mean(np.abs(err[ok]) / a[ok]) * 100) if ok.any() else None, "n": int(len(a))}


def sufficiency(n_upcs: int, n_rows: int) -> dict:
    enough = n_upcs >= config.MIN_UPCS_FOR_MODEL and n_rows >= config.MIN_ROWS_FOR_MODEL
    msg = (f"{n_upcs} independent products / {n_rows} store-price rows "
           f"(thresholds: {config.MIN_UPCS_FOR_MODEL} / {config.MIN_ROWS_FOR_MODEL}). ")
    msg += ("Enough for an exploratory model; conclusions are still tentative."
            if enough else "NOT enough for a reliable ML model - the median-of-comparable-stores baseline is used.")
    return {"enough_data": enough, "message": msg}
