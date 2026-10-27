"""Feature construction. Target-leakage rule: a row's own store price is NEVER used to build its features.

Unit of observation = one (UPC, store) price. Features describe the product (brand, category, pack size) and the
prices of the OTHER stores for the same UPC (leave-one-store-out statistics). The same construction is used at
prediction time for Aphnimandi, whose own price is never an input.
"""
import numpy as np
import pandas as pd

NUM_COLS = ["case_n", "count", "oz", "loo_n", "log_loo_median", "loo_spread"]
CAT_COLS = ["store", "brand", "cat1", "cat2"]
FEATURES = NUM_COLS + CAT_COLS


def _cats(category):
    parts = [p.strip() for p in str(category or "").split(">")]
    return (parts[0] if parts and parts[0] else None, parts[1] if len(parts) > 1 else None)


def product_attributes(sample: pd.DataFrame) -> pd.DataFrame:
    a = sample[["upc", "brand", "category", "case_n", "count", "oz"]].copy()
    a["cat1"], a["cat2"] = zip(*[_cats(c) for c in a["category"]]) if len(a) else ([], [])
    a["case_n"] = a["case_n"].fillna(1)
    return a.drop(columns="category")


def loo_stats(prices: np.ndarray) -> dict:
    med = float(np.median(prices))
    return {"loo_n": len(prices), "loo_median": med, "log_loo_median": float(np.log(med)),
            "loo_min": float(prices.min()), "loo_max": float(prices.max()),
            "loo_spread": float((prices.max() - prices.min()) / med)}


def store_level_table(offers: pd.DataFrame, sample: pd.DataFrame, min_other_stores: int) -> pd.DataFrame:
    """Training table: one row per (UPC, store) that has >= min_other_stores OTHER comparable stores."""
    comp = offers[offers["is_comparable"]]
    per_store = comp.groupby(["upc", "store"])["price_value"].median().reset_index()
    rows = []
    for upc, g in per_store.groupby("upc"):
        for _, r in g.iterrows():
            others = g.loc[g["store"] != r["store"], "price_value"].to_numpy()
            if len(others) >= min_other_stores:
                rows.append({"upc": upc, "store": r["store"], "price": r["price_value"], **loo_stats(others)})
    tbl = pd.DataFrame(rows)
    if tbl.empty:
        return tbl
    tbl = tbl.merge(product_attributes(sample), on="upc", how="left")
    tbl["y_log_ratio"] = np.log(tbl["price"] / tbl["loo_median"])
    return tbl


def aphnimandi_row(upc: str, store_prices: np.ndarray, attrs: pd.Series) -> dict:
    return {"upc": upc, "store": "Aphnimandi", **loo_stats(store_prices),
            **{k: attrs[k] for k in ("brand", "cat1", "cat2", "case_n", "count", "oz")}}
