"""Match the web product (found by exact UPC) to the catalog row and grade the match.

Exact UPC is the base. Brand, name overlap and pack size then raise or lower confidence.
We never merge incomparable pack sizes automatically: a mismatch lowers confidence to 'low'
(-> review status "Uncertain product match") unless a documented per-unit adjustment applies.
"""
import re
from typing import Optional

import config
from src.utils import parse_size

_STOP = {"the", "and", "of", "with", "for", "oz", "count", "ct", "case", "pack"}


def _tokens(text) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if t not in _STOP and len(t) > 1}


def _num(x):
    """NaN/None -> None, else float (Excel round-trips turn missing sizes into NaN)."""
    try:
        return None if x is None or x != x else float(x)
    except (TypeError, ValueError):
        return None


def _close(a: Optional[float], b: Optional[float], tol=0.05) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol * max(a, b)


def match_product(catalog_row: dict, web_title: Optional[str]) -> dict:
    """Return match_confidence (high|medium|low|none), pack_relation, price_divisor and notes."""
    if not web_title:
        return {"match_confidence": "none", "match_score": None, "pack_relation": "unknown",
                "price_divisor": 1, "match_notes": "no web title"}
    notes = []
    name_tokens = _tokens(catalog_row.get("product"))
    title_tokens = _tokens(web_title)
    containment = len(name_tokens & title_tokens) / len(name_tokens) if name_tokens else 0.0
    brand_tokens = _tokens(catalog_row.get("brand"))
    brand_in_title = bool(brand_tokens) and brand_tokens <= title_tokens
    score = 0.4 + 0.2 * brand_in_title + 0.4 * containment

    cat = {k: _num(catalog_row.get(k)) for k in ("case_n", "count", "oz")}
    web = parse_size(web_title)
    cat_case, web_case = int(cat["case_n"] or 1), int(web["case_n"] or 1)
    relation, divisor = "same", 1
    if cat_case != web_case:
        if cat_case > 1 and web_case == 1 and config.PACK_NORMALIZE_UNIT_PRICE:
            relation, divisor = "catalog_case_vs_web_single", cat_case
            notes.append(f"catalog is a case of {cat_case}; compared per unit (documented assumption)")
            score -= 0.1
        else:
            relation = "pack_mismatch"
            notes.append(f"pack size differs (catalog x{cat_case}, web x{web_case})")
    for key in ("count", "oz"):
        if cat[key] and web[key] and not _close(cat[key], float(web[key])):
            relation = "size_mismatch"
            notes.append(f"{key} differs (catalog {cat[key]}, web {web[key]})")
    if relation in ("pack_mismatch", "size_mismatch"):
        score = min(score, 0.4)
    if not brand_in_title:
        notes.append("brand not found in web title")
    conf = "high" if score >= 0.8 else "medium" if score >= 0.6 else "low"
    return {"match_confidence": conf, "match_score": round(score, 2), "pack_relation": relation,
            "price_divisor": divisor, "match_notes": "; ".join(notes)}
