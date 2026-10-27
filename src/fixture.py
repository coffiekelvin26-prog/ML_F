"""SYNTHETIC test data. Never real prices.

Generates fake UPCitemdb-style lookup results (same cache format as the real scraper, source_mode =
'fixture_synthetic') so the cleaning / modelling / flagging steps can be developed offline.

Ground truth is known by construction: ~20% of catalog prices are pushed 25% above the simulated market,
~10% pushed 20% below, so we can check that the flagging logic recovers them.
"""
import json
import logging

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
US_STORES = ["Walmart", "Amazon", "Target", "Vitacost", "iHerb", "eBay", "Walmart Marketplace", "Kroger", "Walgreens"]
STORE_BIAS = {"Walmart": 0.97, "Amazon": 1.00, "Target": 1.03, "Vitacost": 0.95, "iHerb": 0.96,
              "eBay": 0.92, "Walmart Marketplace": 1.08, "Kroger": 1.02, "Walgreens": 1.10}


def generate_fixture(sample: pd.DataFrame, cache_dir, seed: int = None) -> None:
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    stamp = "2000-01-01T00:00:00+00:00"
    truth = []
    for _, r in sample.iterrows():
        aph = r["aph_price"]
        u = rng.random()
        bias = 1.25 if u < 0.20 else (0.80 if u < 0.30 else 1.0)      # how far Aphnimandi sits from "market"
        market = aph / bias / rng.uniform(0.97, 1.03)
        title = f"{r['brand']} {r['product']} {r['size'] if isinstance(r['size'], str) else ''}".strip()
        if rng.random() < 0.05 and isinstance(r["size"], str) and "case" in r["size"].lower():
            title = f"{r['brand']} {r['product']} 1 count"             # web page is a single unit, catalog is a case
        v = rng.random()
        if v < 0.05:
            res = {"lookup_status": "error", "error": "Timeout (synthetic)"}
        elif v < 0.08:
            res = {"lookup_status": "not_found", "http_status": 404}
        elif v < 0.17:
            res = {"lookup_status": "ok_no_offers", "title": title, "offers": [], "http_status": 200}
        else:
            n = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8], p=[.08, .14, .2, .2, .16, .1, .07, .05]))
            offers = []
            for store in rng.choice(US_STORES, size=min(n, len(US_STORES)), replace=False):
                p = market * STORE_BIAS[store] * rng.lognormal(0, 0.05)
                if rng.random() < 0.03:
                    p *= 5                                              # outlier
                offers.append({"store_raw": store, "price_raw": f"${p:,.2f}", "currency_raw": None,
                               "condition_raw": None, "shipping_raw": None,
                               "link": f"https://example.invalid/{store.replace(' ', '-').lower()}/{r['upc']}"})
            if rng.random() < 0.25:
                offers.append({"store_raw": "eBay UK Used", "price_raw": f"£{market * 0.6:,.2f}", "currency_raw": None,
                               "condition_raw": None, "shipping_raw": None, "link": "https://example.invalid/ebay-uk"})
            if rng.random() < 0.15:
                offers.append({"store_raw": "eBay US Used", "price_raw": f"${market * 0.5:,.2f}", "currency_raw": None,
                               "condition_raw": None, "shipping_raw": None, "link": "https://example.invalid/ebay-used"})
            res = {"lookup_status": "ok_offers", "title": title, "offers": offers, "http_status": 200}
        res.update({"upc": r["upc"], "source_url": f"fixture://{r['upc']}", "source_mode": "fixture_synthetic",
                    "collected_at": stamp})
        (cache_dir / f"{r['upc']}.json").write_text(json.dumps(res, indent=1))
        truth.append({"upc": r["upc"], "injected_aph_bias": bias})
    pd.DataFrame(truth).to_csv(config.RAW_DIR / "fixture_ground_truth.csv", index=False)
    log.warning("FIXTURE MODE: wrote SYNTHETIC lookup results for %d UPCs. These are not real prices.", len(sample))
