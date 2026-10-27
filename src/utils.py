"""Pure helper functions (no I/O) so they are easy to unit-test."""
import math
import re
from typing import Optional

# --------------------------------------------------------------------------- UPC
VALID_LENGTHS = (8, 12, 13, 14)


def normalize_upc(value) -> Optional[str]:
    """Return the UPC/EAN/GTIN as a digit string, preserving leading zeros.

    Returns None when the value is not a plausible code. Codes of unusual length
    (e.g. 11 digits, which usually means a lost leading zero) are REJECTED rather
    than silently repaired, so different codes are never treated as equal.
    """
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        value = int(value) if value.is_integer() else value
    s = re.sub(r"[\s\-]", "", str(value).strip())
    if re.fullmatch(r"\d+\.0+", s):          # "12345.0" produced by Excel/pandas float casts
        s = s.split(".")[0]
    if not s.isdigit() or len(s) not in VALID_LENGTHS:
        return None
    return s


def gtin14(code: str) -> str:
    """Canonical comparison key: UPC-A (12), EAN-13 and GTIN-14 all map to 14 digits."""
    return code.zfill(14)


def same_product_code(a: str, b: str) -> bool:
    return gtin14(a) == gtin14(b)


def gtin_checksum_valid(code: Optional[str]) -> bool:
    if not code or not code.isdigit() or len(code) not in VALID_LENGTHS:
        return False
    digits = [int(c) for c in code]
    check, body = digits[-1], digits[:-1][::-1]
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(body))
    return (10 - total % 10) % 10 == check


# ------------------------------------------------------------------------- price
_CURRENCY_TOKENS = [
    ("CA$", "CAD"), ("C$", "CAD"), ("CAD", "CAD"),
    ("AU$", "AUD"), ("A$", "AUD"), ("AUD", "AUD"),
    ("US$", "USD"), ("USD", "USD"), ("$", "USD"),
    ("£", "GBP"), ("GBP", "GBP"), ("€", "EUR"), ("EUR", "EUR"),
]
_UNIT_PRICE = re.compile(r"/\s*(fl\.?\s*oz|oz|ea|each|ct|count|lb|g|ml)\b", re.I)


def _to_float(num: str) -> Optional[float]:
    num = num.strip(".,")
    if not num:
        return None
    if "," in num and "." in num:
        if num.rfind(",") > num.rfind("."):          # 1.299,99
            num = num.replace(".", "").replace(",", ".")
        else:                                        # 1,299.99
            num = num.replace(",", "")
    elif "," in num:
        parts = num.split(",")
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):   # 1,299 / 1,299,000
            num = "".join(parts)
        elif len(parts) == 2 and len(parts[1]) in (1, 2):            # 16,13
            num = parts[0] + "." + parts[1]
        else:
            return None
    elif num.count(".") > 1:
        parts = num.split(".")
        if all(len(p) == 3 for p in parts[1:]):                      # 1.299.000
            num = "".join(parts)
        else:
            return None
    try:
        return float(num)
    except ValueError:
        return None


def parse_price(raw, currency_hint: Optional[str] = None) -> dict:
    """Safely parse a price string.

    Returns {value, currency, status, raw}. status is one of:
    ok | missing | ambiguous (range / several numbers) | unit_price (e.g. $0.34/each) | unparsed
    The original string is always preserved in `raw`.
    """
    out = {"value": None, "currency": (currency_hint or None), "status": "missing", "raw": raw}
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return out
    text = str(raw).strip()
    if not text or text.lower() in ("none", "nan", "n/a", "-"):
        return out
    if _UNIT_PRICE.search(text):
        out["status"] = "unit_price"
        return out
    compact = text.upper().replace(" ", "")
    cur = currency_hint.upper() if currency_hint else None
    for token, code in _CURRENCY_TOKENS:
        if token in compact:
            cur = code
            break
    out["currency"] = cur
    numbers = re.findall(r"\d[\d.,]*", text)
    if len(numbers) != 1:
        out["status"] = "ambiguous" if numbers else "unparsed"
        return out
    value = _to_float(numbers[0])
    if value is None:
        out["status"] = "unparsed"
        return out
    out["value"], out["status"] = value, "ok"
    return out


# -------------------------------------------------------------------------- size
def parse_size(text) -> dict:
    """Extract pack/size information from free text such as '8 Oz (Case of 12)' or '60 Veg Caps'."""
    s = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text).lower()
    info = {"case_n": None, "count": None, "oz": None}
    m = re.search(r"(?:case|pack|set|box)\s*of\s*(\d+)", s) or re.search(r"\b(\d+)\s*[- ]?(?:pk|pack)\b", s)
    if m:
        info["case_n"] = int(m.group(1))
    m = re.search(
        r"(\d+)\s*(?:veg\s*caps?|vegcaps?|vcaps?|caps?|capsules?|soft\s*gels?|softgels?|tabs?|tablets?|"
        r"gummies|lozenges|count|ct|bags?|tea\s*bags?)\b", s)
    if m:
        info["count"] = int(m.group(1))
    m = re.search(r"(\d*\.?\d+)\s*(?:fl\.?\s*oz|oz)\b", s)
    if m:
        info["oz"] = float(m.group(1))
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:grams?|g)\b", s)
        if m:
            info["oz"] = round(float(m.group(1)) / 28.3495, 3)
    return info


# ------------------------------------------------------------------------- store
_CANONICAL = {
    "walmart": "Walmart", "wal-mart": "Walmart", "walmart.com": "Walmart", "wal-mart.com": "Walmart",
    "ebay": "eBay", "ebay.com": "eBay", "amazon": "Amazon", "amazon.com": "Amazon",
    "target": "Target", "target.com": "Target", "vitacost": "Vitacost", "vitacost.com": "Vitacost",
    "iherb": "iHerb", "iherb.com": "iHerb", "kroger": "Kroger", "walgreens": "Walgreens",
}
_MARKETS = {"uk": "UK", "ca": "CA", "au": "AU", "de": "DE"}


def normalize_store(raw) -> dict:
    """Normalise a store name WITHOUT merging genuinely different sellers.

    'eBay US Used' -> store eBay, condition used.  'eBay UK' -> store eBay, market UK (kept apart from US).
    'Walmart Marketplace' stays 'Walmart Marketplace' (third-party sellers are not the retailer).
    """
    s = re.sub(r"\s+", " ", str(raw or "")).strip()
    low = s.lower()
    condition = "new"
    if re.search(r"\b(used|pre-?owned|open box)\b", low):
        condition = "used"
    elif re.search(r"\brefurb", low):
        condition = "refurbished"
    market = "US"
    for token, code in _MARKETS.items():
        if re.search(rf"\b{token}\b", low) or low.endswith(f".co.{token}") or low.endswith(f".{token}"):
            market = code
    marketplace = "marketplace" in low
    base = re.sub(r"\b(used|new|us|uk|ca|au|de|marketplace|pre-?owned|refurbished|open box)\b", " ", low)
    base = re.sub(r"\s+", " ", base).strip(" .-")
    key = base.replace(" ", "")
    name = _CANONICAL.get(base) or _CANONICAL.get(key) or base.title()
    if marketplace and name:
        name = f"{name} Marketplace"
    return {"store": name or None, "market": market, "condition": condition, "marketplace": marketplace}


# -------------------------------------------------------------------- comparison
def discrepancy(aph_price: float, reference: float, threshold_pct: float):
    """Return (abs_diff, pct_diff, status) where pct is relative to the reference price."""
    if reference is None or reference <= 0 or aph_price is None or aph_price != aph_price:
        return None, None, "Prediction unavailable"
    diff = aph_price - reference
    pct = diff / reference * 100.0
    if pct > threshold_pct:
        return diff, pct, "Review — above reference"
    if pct < -threshold_pct:
        return diff, pct, "Review — below reference"
    return diff, pct, "Normal"
