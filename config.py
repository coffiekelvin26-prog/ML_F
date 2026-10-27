"""Central configuration. Every value can be overridden with an environment variable (PI_*)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env(name, default, cast=str):
    v = os.getenv(f"PI_{name}")
    return cast(v) if v is not None else default


def _bool(v):
    return str(v).lower() in ("1", "true", "yes")


# ---------- paths (all relative to the project folder, overridable) ----------
INPUT_DIR = Path(_env("INPUT_DIR", ROOT / "data" / "input"))
RAW_DIR = Path(_env("RAW_DIR", ROOT / "data" / "raw"))
PROC_DIR = Path(_env("PROC_DIR", ROOT / "data" / "processed"))
OUT_DIR = Path(_env("OUT_DIR", ROOT / "data" / "output"))
CATALOG_XLSX = Path(_env("CATALOG", INPUT_DIR / "Herbspro Catalog - Apnimandi - with synthetic prices.xlsx"))
CACHE_DIR = RAW_DIR / "cache"
FIXTURE_CACHE_DIR = RAW_DIR / "cache_fixture"

# ---------- sampling ----------
SAMPLE_SIZE = _env("SAMPLE_SIZE", 100, int)
RANDOM_SEED = _env("SEED", 42, int)
EXCLUDE_SHARED_UPCS = _env("EXCLUDE_SHARED_UPCS", True, _bool)      # UPCs used by >1 catalog row
REQUIRE_VALID_CHECKSUM = _env("REQUIRE_VALID_CHECKSUM", True, _bool)
REPEAT_SAMPLE = _env("REPEAT_SAMPLE", False, _bool)                  # True = ignore the used-UPC tracker

# ---------- scraping ----------
UPCITEMDB_HTML_URL = "https://www.upcitemdb.com/upc/{upc}"
UPCITEMDB_API_URL = "https://api.upcitemdb.com/prod/trial/lookup"   # free trial tier (rate limited)
UPCITEMDB_API_URL_KEYED = "https://api.upcitemdb.com/prod/v1/lookup"
UPCITEMDB_API_KEY = os.getenv("UPCITEMDB_API_KEY")                   # optional, never hard-code
USER_AGENT = _env("USER_AGENT", "price-intelligence-research/0.1 (contact: set PI_USER_AGENT)")
REQUEST_DELAY_SECONDS = _env("DELAY", 3.0, float)
REQUEST_TIMEOUT = _env("TIMEOUT", 20, int)
MAX_RETRIES = _env("RETRIES", 3, int)
BACKOFF_FACTOR = 2.0
RESPECT_ROBOTS = _env("RESPECT_ROBOTS", True, _bool)
STOP_AFTER_CONSECUTIVE_BLOCKS = 2        # never try to get around 403/429 - stop instead

# ---------- cleaning ----------
ASSUME_USD_IF_NO_CURRENCY = _env("ASSUME_USD", True, _bool)   # flagged in output when used
ALLOWED_MARKET = "US"
OUTLIER_FACTOR = 3.0                      # offer > 3x or < 1/3 of product median (needs >=4 offers)
PACK_NORMALIZE_UNIT_PRICE = _env("PACK_NORMALIZE", True, _bool)  # compare catalog "Case of N" per unit when web page is a single unit

# ---------- modelling / flagging ----------
MIN_COMPARABLE_STORES = _env("MIN_STORES", 2, int)
FLAG_THRESHOLD_PCT = _env("FLAG_PCT", 10.0, float)            # initial example, NOT a universal pricing rule
MIN_UPCS_FOR_MODEL = 50
MIN_ROWS_FOR_MODEL = 150
MIN_IMPROVEMENT_OVER_BASELINE = 0.05      # model must beat baseline MAE by >=5% in grouped CV
CV_FOLDS = 5
