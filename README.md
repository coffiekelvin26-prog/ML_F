# Price Intelligence – proof of concept (100 random UPCs)

Pipeline: **sample UPCs → scrape web prices → clean/normalise → baseline + ML reference price → flag for review**.
It only produces *recommendations for human review*; it never changes live prices.

## Install and run (Windows PowerShell, from this folder)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) Offline test with SYNTHETIC web data (no internet needed)
python main.py all --mode fixture

# 2) Real run – scrape UPCitemdb pages (polite: 3 s delay, cached, resumable)
python main.py all --mode html
#    or the UPCitemdb API (free trial tier is rate-limited; key optional via env var UPCITEMDB_API_KEY)
python main.py all --mode api

# Individual steps:  python main.py sample | scrape | clean | model
# Re-try failed lookups:    python main.py scrape --mode html --retry-failed
# New non-overlapping 100:  python main.py all --mode html --new-batch
# Tests:                    python -m unittest discover -s tests -v
```
Before a real `html` run set a contact in your user-agent: `$env:PI_USER_AGENT="price-research (you@example.com)"`.
Fixture runs write into the same `data/` folders – delete `data/output`, `data/raw`, `data/processed` before a real run.

## What each file does
| File | Role |
|---|---|
| `config.py` | All settings (paths, seed, sample size, delay, flag threshold…). Override with `PI_*` env vars. |
| `src/sample_upcs.py` | Reads the catalog (UPC kept as text), validates UPCs, seeded sample → `sampled_upcs.xlsx`. Skips shared UPCs and checksum-invalid codes by default. |
| `src/scraper.py` | Replaces `web_url_upc.py`. Statuses `ok_offers / ok_no_offers / not_found / parse_failed / blocked / error`, retries with backoff, robots.txt check, per-UPC cache, resume. |
| `src/clean_data.py`, `src/utils.py` | Replace `weburlcsv_normalized.py`. Safe price parsing, currency kept, stores normalised without wrong merges, used/foreign/outlier offers excluded. |
| `src/match_products.py` | Match confidence (UPC + brand + name overlap + pack size). |
| `src/features.py`, `src/train_model.py`, `src/evaluate_model.py` | Leave-one-store-out features, grouped CV, baseline vs Linear / RandomForest / XGBoost. |
| `src/predict_and_flag.py`, `src/export_results.py` | Reference price, discrepancy, review status, Excel exports. |

## Outputs (`data/output/`, plus `data/raw/raw_web_prices.csv`)
`sampled_upcs.xlsx`, `raw_web_prices.csv`, `cleaned_store_prices.csv`, `price_comparison.xlsx`,
`model_predictions.xlsx`, `flagged_products.xlsx` (sheets: Needs review / All products / Summary), `model_evaluation.json`.

## How the modelling is set up (and its limits)
* Target: price at a store relative to the median of the **other** stores for the same UPC (log ratio). A row's own price is never an input.
* Split: `GroupKFold` by UPC, so a product is never in both train and test.
* The ML model replaces the plain median **only if** there is enough data (≥50 products, ≥150 store-price rows) **and** it beats the baseline MAE by ≥5 %. Otherwise the median baseline is used and the JSON says why.
* Review status uses `±10 %` (config `FLAG_THRESHOLD_PCT`) – an initial example, not a pricing rule.
* "Case of N" catalog items are compared **per unit** against single-unit web pages (documented assumption, `PACK_NORMALIZE_UNIT_PRICE`).

## Known limitations
* The live UPCitemdb page layout and API field names could not be verified from the build environment (no internet). The parser finds columns by header text and reports `parse_failed` if the layout is unrecognised – check the first few cached files in `data/raw/cache/`.
* The Aphnimandi price column in the current catalog is **synthetic** (labelled in the file). Any flag computed from it is a pipeline test only.
* Fixture mode uses simulated web prices with known injected deviations; metrics from fixture runs say nothing about real-world accuracy.
