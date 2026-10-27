"""Clean raw web offers (improved weburlcsv_normalized.py).

Outputs
  data/output/cleaned_store_prices.csv  - long format, one row per product-store offer, with validity reasons
  data/output/price_comparison.xlsx     - one row per sampled UPC, one column per store (median of comparable offers)
"""
import logging

import numpy as np
import pandas as pd

import config
from src.export_results import write_excel
from src.match_products import match_product
from src.utils import normalize_store, parse_price

log = logging.getLogger(__name__)
SYNTH_NOTE = ("SYNTHETIC DATA: web prices in this workbook come from fixture mode and/or the Aphnimandi price column "
              "is synthetic. Do not use for pricing decisions.")


def clean_offers(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["store_raw"].notna() & (raw["store_raw"].astype(str).str.strip() != "")].copy()
    if df.empty:
        return df.assign(price_value=[], currency=[], store=[], market=[], condition=[], is_comparable=[])
    parsed = [parse_price(p, c if isinstance(c, str) and c else None)
              for p, c in zip(df["price_raw"], df["currency_raw"])]
    df["price_value"] = [p["value"] for p in parsed]
    df["currency"] = [p["currency"] for p in parsed]
    df["price_status"] = [p["status"] for p in parsed]
    df["currency_assumed"] = False
    if config.ASSUME_USD_IF_NO_CURRENCY:
        mask = df["currency"].isna() & df["price_value"].notna()
        df.loc[mask, ["currency", "currency_assumed"]] = ["USD", True]
    stores = [normalize_store(s) for s in df["store_raw"]]
    df["store"] = [s["store"] for s in stores]
    df["market"] = [s["market"] for s in stores]
    df["condition"] = [s["condition"] for s in stores]
    cond_raw = df["condition_raw"].fillna("").str.lower()
    df.loc[cond_raw.str.contains("used|pre-owned"), "condition"] = "used"
    df.loc[cond_raw.str.contains("refurb"), "condition"] = "refurbished"

    before = len(df)
    df = df.drop_duplicates(["upc", "store", "market", "condition", "currency", "price_value", "link"]).copy()
    log.info("Removed %d duplicate offers", before - len(df))

    reasons = []
    for _, r in df.iterrows():
        why = []
        if r["price_status"] != "ok" or r["price_value"] is None or r["price_value"] != r["price_value"]:
            why.append(f"price_{r['price_status']}")
        elif r["price_value"] <= 0:
            why.append("non_positive_price")
        if r["condition"] != "new":
            why.append(f"condition_{r['condition']}")
        if r["currency"] != "USD":
            why.append(f"currency_{r['currency']}")
        if r["market"] != config.ALLOWED_MARKET:
            why.append(f"market_{r['market']}")
        reasons.append(why)
    df["exclusion_reasons"] = [";".join(w) for w in reasons]

    # outlier screen: only among otherwise-valid offers, needs >=4 offers for a stable median
    ok = df["exclusion_reasons"] == ""
    med = df[ok].groupby("upc")["price_value"].transform("median")
    cnt = df[ok].groupby("upc")["price_value"].transform("size")
    out = (cnt >= 4) & ((df.loc[ok, "price_value"] > config.OUTLIER_FACTOR * med) |
                        (df.loc[ok, "price_value"] < med / config.OUTLIER_FACTOR))
    df.loc[out[out].index, "exclusion_reasons"] = "outlier_vs_product_median"
    df["is_comparable"] = df["exclusion_reasons"] == ""
    return df.reset_index(drop=True)


def build_matches(sample: pd.DataFrame, raw: pd.DataFrame, lookup_log: pd.DataFrame) -> pd.DataFrame:
    titles = raw.dropna(subset=["title"]).drop_duplicates("upc").set_index("upc")["title"]
    status = lookup_log.set_index("upc")["lookup_status"]
    rows = []
    for _, r in sample.iterrows():
        m = match_product(r.to_dict(), titles.get(r["upc"]))
        rows.append({"upc": r["upc"], "web_title": titles.get(r["upc"]),
                     "lookup_status": status.get(r["upc"], "not_attempted"), **m})
    return pd.DataFrame(rows)


def pivot_prices(offers: pd.DataFrame) -> pd.DataFrame:
    comp = offers[offers["is_comparable"]]
    if comp.empty:
        return pd.DataFrame(columns=["upc"])
    per_store = comp.groupby(["upc", "store"])["price_value"].median().reset_index()   # median, not min
    pv = per_store.pivot(index="upc", columns="store", values="price_value")
    pv = pv[pv.notna().sum().sort_values(ascending=False).index]
    pv.columns = [f"${c}" for c in pv.columns]
    return pv.reset_index()


def run(sample: pd.DataFrame, synthetic: bool = False):
    raw = pd.read_csv(config.RAW_DIR / "raw_web_prices.csv", dtype=str, keep_default_na=False, na_values=[""])
    lookup_log = pd.read_csv(config.RAW_DIR / "lookup_log.csv", dtype={"upc": str})
    offers = clean_offers(raw)
    for col in ("price_value",):
        offers[col] = pd.to_numeric(offers[col], errors="coerce")
    matches = build_matches(sample, raw, lookup_log)
    offers = offers.merge(matches[["upc", "match_confidence", "pack_relation"]], on="upc", how="left")

    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["upc", "lookup_status", "title", "store_raw", "store", "market", "condition", "price_raw", "price_value",
            "currency", "currency_assumed", "price_status", "is_comparable", "exclusion_reasons", "match_confidence",
            "pack_relation", "link", "source_url", "source_mode", "collected_at"]
    offers[[c for c in keep if c in offers.columns]].to_csv(config.OUT_DIR / "cleaned_store_prices.csv", index=False)
    matches.to_csv(config.PROC_DIR / "product_matches.csv", index=False)

    comp = offers[offers["is_comparable"]]
    stats = comp.groupby("upc")["price_value"].agg(comparable_offers="size", median_price="median",
                                                   min_price="min", max_price="max")
    stores = comp.groupby("upc")["store"].nunique().rename("comparable_stores")
    wide = (sample[["upc", "sku", "brand", "product", "size", "category", "aph_price"]]
            .merge(matches[["upc", "lookup_status", "web_title", "match_confidence", "pack_relation"]], on="upc", how="left")
            .merge(stats, on="upc", how="left").merge(stores, on="upc", how="left")
            .merge(pivot_prices(offers), on="upc", how="left"))
    wide[["comparable_offers", "comparable_stores"]] = wide[["comparable_offers", "comparable_stores"]].fillna(0).astype(int)
    excluded = offers[~offers["is_comparable"]][["upc", "store_raw", "price_raw", "exclusion_reasons", "link"]]
    write_excel({"Price comparison": wide, "Excluded offers": excluded, "Lookup status": lookup_log},
                config.OUT_DIR / "price_comparison.xlsx", text_cols=["upc", "sku"], money_cols=["aph_price"],
                note=SYNTH_NOTE if synthetic else None)
    log.info("Offers: %d total, %d comparable (%d UPCs with >=1 comparable offer)",
             len(offers), len(comp), comp["upc"].nunique())
    return offers, matches
