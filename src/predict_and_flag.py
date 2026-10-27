"""Reference price per sampled UPC, discrepancy vs Aphnimandi, and review status."""
import numpy as np
import pandas as pd

import config
from src.features import aphnimandi_row, product_attributes, FEATURES
from src.utils import discrepancy

FAILED = {"error", "blocked", "parse_failed", "not_attempted"}


def build_report(sample, offers, matches, model_result) -> pd.DataFrame:
    attrs = product_attributes(sample).set_index("upc")
    m = matches.set_index("upc")
    comp = offers[offers["is_comparable"]] if len(offers) else offers
    per_store = comp.groupby(["upc", "store"])["price_value"].median().reset_index() if len(comp) else pd.DataFrame(columns=["upc", "store", "price_value"])
    fitted = model_result.get("fitted")
    rows = []
    for _, s in sample.iterrows():
        upc = s["upc"]
        mi = m.loc[upc] if upc in m.index else {}
        g = per_store[per_store["upc"] == upc]
        prices = g["price_value"].to_numpy()
        links = comp[comp["upc"] == upc].dropna(subset=["link"]).drop_duplicates("store").sort_values("price_value")["link"].head(3)
        divisor = int(mi.get("price_divisor", 1) or 1) if isinstance(mi, pd.Series) else 1
        aph = s["aph_price"]
        row = {"upc": upc, "product_name": s["product"], "brand": s["brand"], "category": s["category"],
               "aph_price_current": aph, "pack_adjustment_divisor": int(divisor),
               "aph_price_compared": (aph / divisor) if aph == aph else np.nan,
               "lookup_status": mi.get("lookup_status"), "match_confidence": mi.get("match_confidence"),
               "comparable_stores": len(prices), "comparable_offers": int((comp["upc"] == upc).sum()) if len(comp) else 0,
               "baseline_median_price": np.nan, "model_predicted_price": np.nan, "reference_price": np.nan,
               "reference_method": None, "market_low": prices.min() if len(prices) else np.nan,
               "market_high": prices.max() if len(prices) else np.nan, "model_cv_mape_pct": np.nan,
               "abs_difference": np.nan, "pct_difference": np.nan, "review_status": None, "review_reason": None,
               "source_links": "; ".join(links), "match_notes": mi.get("match_notes") if isinstance(mi, pd.Series) else None}

        status = reason = None
        if mi.get("lookup_status") in FAILED:
            status, reason = "Prediction unavailable", f"web lookup did not complete ({mi.get('lookup_status')})"
        elif aph != aph:
            status, reason = "Prediction unavailable", "no Aphnimandi price in catalog"
        elif len(prices) < config.MIN_COMPARABLE_STORES:
            status, reason = "Insufficient comparable prices", f"{len(prices)} comparable store(s); need {config.MIN_COMPARABLE_STORES}"
        elif mi.get("match_confidence") in ("low", "none"):
            status, reason = "Uncertain product match", mi.get("match_notes") or "low match confidence"
        else:
            baseline = float(np.median(prices))
            ref, method = baseline, "median of comparable stores"
            row["baseline_median_price"] = baseline
            if fitted is not None:
                feat = pd.DataFrame([aphnimandi_row(upc, prices, attrs.loc[upc])])[FEATURES]
                pred = baseline * float(np.exp(np.clip(fitted.predict(feat)[0], -1, 1)))
                row["model_predicted_price"], ref = pred, pred
                method, row["model_cv_mape_pct"] = model_result["chosen"], model_result.get("cv_mae_pct") or np.nan
            row["reference_price"], row["reference_method"] = ref, method
            diff, pct, status = discrepancy(row["aph_price_compared"], ref, config.FLAG_THRESHOLD_PCT)
            row["abs_difference"], row["pct_difference"] = diff, pct
            inside = row["market_low"] <= row["aph_price_compared"] <= row["market_high"]
            reason = (f"{pct:+.1f}% vs reference (threshold ±{config.FLAG_THRESHOLD_PCT:g}%)"
                      + ("; price lies inside the observed store range" if inside else "; price lies outside the observed store range"))
            if divisor > 1:
                reason += f"; compared per unit (case of {int(divisor)})"
            if mi.get("match_confidence") == "medium":
                reason += "; match confidence medium"
        row["review_status"], row["review_reason"] = status, reason
        rows.append(row)
    return pd.DataFrame(rows)
