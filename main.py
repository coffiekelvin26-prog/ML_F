"""Price intelligence pipeline.   python main.py all --mode fixture      (offline test, SYNTHETIC web data)
                                 python main.py all --mode html         (live UPCitemdb page scrape)
                                 python main.py all --mode api          (UPCitemdb API; key via UPCITEMDB_API_KEY optional)
Steps can also be run one at a time: sample | scrape | clean | model
"""
import argparse
import json
import logging
import sys

import pandas as pd

import config
from src import clean_data, features, predict_and_flag, sample_upcs, scraper, train_model
from src.export_results import write_excel

log = logging.getLogger("pipeline")
STEPS = ["sample", "scrape", "clean", "model"]


def _is_synthetic(sample: pd.DataFrame, mode: str) -> bool:
    return mode == "fixture" or sample["price_source"].astype(str).str.contains("SYNTHETIC", case=False).any()


def step_model(sample, offers, matches, synthetic):
    tbl = features.store_level_table(offers, sample, config.MIN_COMPARABLE_STORES) if len(offers) else pd.DataFrame()
    result = train_model.train_and_evaluate(tbl)
    report = predict_and_flag.build_report(sample, offers, matches, result)

    counts = report["review_status"].value_counts().to_dict()
    summary = pd.DataFrame({"review_status": list(counts), "products": list(counts.values())})
    note = clean_data.SYNTH_NOTE if synthetic else None
    cols = ["upc", "product_name", "brand", "aph_price_current", "aph_price_compared", "reference_price",
            "reference_method", "baseline_median_price", "model_predicted_price", "comparable_stores",
            "abs_difference", "pct_difference", "market_low", "market_high", "review_status", "review_reason",
            "match_confidence", "source_links"]
    money = ["aph_price_current", "aph_price_compared", "reference_price", "baseline_median_price",
             "model_predicted_price", "abs_difference", "market_low", "market_high"]
    write_excel({"Predictions": report}, config.OUT_DIR / "model_predictions.xlsx", text_cols=["upc"],
                money_cols=money, pct_cols=["pct_difference", "model_cv_mape_pct"], note=note)
    needs = report[report["review_status"].str.startswith("Review", na=False)].sort_values("pct_difference", ascending=False)
    write_excel({"Needs review": needs[cols], "All products": report[cols], "Summary": summary},
                config.OUT_DIR / "flagged_products.xlsx", text_cols=["upc"], money_cols=money,
                pct_cols=["pct_difference"], note=note)

    evaluation = {k: v for k, v in result.items() if k != "fitted"}
    evaluation.update({"flag_threshold_pct": config.FLAG_THRESHOLD_PCT, "min_comparable_stores": config.MIN_COMPARABLE_STORES,
                       "status_counts": counts, "synthetic_data_warning": note})
    (config.OUT_DIR / "model_evaluation.json").write_text(json.dumps(evaluation, indent=2, default=float))
    log.info("Status counts: %s", counts)
    return report, evaluation


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--mode", choices=["html", "api", "fixture"], default="html")
    ap.add_argument("--new-batch", action="store_true", help="draw a new sample that excludes previously used UPCs")
    ap.add_argument("--retry-failed", action="store_true", help="re-try UPCs whose cached lookup failed/was blocked")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    todo = STEPS if args.step == "all" else [args.step]
    sample = sample_upcs.run(new_batch=args.new_batch)
    synthetic = _is_synthetic(sample, args.mode)
    if synthetic:
        log.warning("SYNTHETIC DATA IN USE (fixture web data and/or synthetic Aphnimandi prices). Outputs are tests only.")
    if "scrape" in todo:
        scraper.run(sample, args.mode, args.retry_failed)
    if "clean" in todo or "model" in todo:
        offers, matches = clean_data.run(sample, synthetic) if "clean" in todo else (None, None)
    if "model" in todo:
        if offers is None:
            offers = pd.read_csv(config.OUT_DIR / "cleaned_store_prices.csv", dtype={"upc": str})
            matches = pd.read_csv(config.PROC_DIR / "product_matches.csv", dtype={"upc": str})
        step_model(sample, offers, matches, synthetic)
    log.info("Done. Outputs are in %s", config.OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
