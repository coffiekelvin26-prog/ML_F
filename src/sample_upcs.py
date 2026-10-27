"""Load the Excel catalog(s) and draw a reproducible random sample of unique UPCs."""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.utils import gtin14, gtin_checksum_valid, normalize_upc, parse_size

log = logging.getLogger(__name__)

COLUMN_ALIASES = {
    "upc": ["upc", "barcode", "gtin", "ean"],
    "sku": ["sku"],
    "brand": ["brandname", "brand"],
    "product": ["productname", "product name", "name", "title"],
    "size": ["size"],
    "size2": ["size 2", "size2"],
    "category": ["category"],
}


def _find(columns, aliases):
    lowered = {str(c).strip().lower(): c for c in columns}
    for a in aliases:
        if a in lowered:
            return lowered[a]
    return None


def load_catalog(path: Path = None) -> pd.DataFrame:
    """Read every sheet of the catalog workbook (UPC kept as text) into one standard frame."""
    path = Path(path or config.CATALOG_XLSX)
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    frames = []
    for sheet, df in sheets.items():
        cols = {k: _find(df.columns, v) for k, v in COLUMN_ALIASES.items()}
        if cols["upc"] is None or cols["brand"] is None or cols["product"] is None:
            log.info("Sheet %r is not a product catalog (needs UPC, brand and product columns) - skipped", sheet)
            continue
        price_col = next((c for c in df.columns if str(c).strip().lower().startswith("price")), None)
        src_col = next((c for c in df.columns if str(c).strip().lower() == "price source"), None)
        out = pd.DataFrame({k: (df[c] if c is not None else None) for k, c in cols.items()})
        out["aph_price"] = pd.to_numeric(df[price_col], errors="coerce") if price_col else np.nan
        out["price_source"] = df[src_col] if src_col else ("unknown" if price_col else None)
        out["source_catalog"] = f"{path.name} | {sheet}"
        frames.append(out)
    if not frames:
        raise ValueError(f"No usable sheet found in {path}")
    cat = pd.concat(frames, ignore_index=True)
    cat["upc_raw"] = cat["upc"]
    cat["upc"] = cat["upc_raw"].map(normalize_upc)
    return cat


def build_universe(cat: pd.DataFrame) -> pd.DataFrame:
    """One row per unique valid UPC with data-quality flags."""
    total = len(cat)
    valid = cat[cat["upc"].notna()].copy()
    valid["gtin14"] = valid["upc"].map(gtin14)
    counts = valid.groupby("gtin14")["upc"].transform("size")
    valid["n_catalog_rows"] = counts
    valid["checksum_valid"] = valid["upc"].map(gtin_checksum_valid)
    uni = valid.drop_duplicates("gtin14", keep="first").copy()
    log.info("Catalog rows: %d | rows with well-formed UPC: %d | unique UPCs: %d",
             total, len(valid), len(uni))
    log.info("Shared UPCs (>1 row): %d | failing checksum: %d",
             int((uni.n_catalog_rows > 1).sum()), int((~uni.checksum_valid).sum()))
    return uni.sort_values("upc").reset_index(drop=True)


def _used_path():
    return config.PROC_DIR / "used_upcs.json"


def load_used() -> set:
    p = _used_path()
    return set(json.loads(p.read_text())) if p.exists() else set()


def draw_sample(universe: pd.DataFrame, size: int, seed: int, used: set,
                exclude_shared: bool, require_checksum: bool, repeat: bool) -> pd.DataFrame:
    pool = universe.copy()
    if exclude_shared:
        pool = pool[pool.n_catalog_rows == 1]
    if require_checksum:
        pool = pool[pool.checksum_valid]
    if not repeat:
        pool = pool[~pool.upc.isin(used)]
    pool = pool.sort_values("upc").reset_index(drop=True)      # deterministic order before sampling
    n = min(size, len(pool))
    if n < size:
        log.warning("Only %d eligible UPCs available (requested %d)", n, size)
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    sample = pool.iloc[sorted(idx)].copy()
    sample["sample_seed"] = seed
    return sample.reset_index(drop=True)


def run(new_batch: bool = False) -> pd.DataFrame:
    """Create (or reuse) data/output/sampled_upcs.xlsx. Re-running reuses the file so the run is resumable."""
    from src.export_results import write_excel
    out_path = config.OUT_DIR / "sampled_upcs.xlsx"
    config.PROC_DIR.mkdir(parents=True, exist_ok=True)
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    used = load_used()
    if out_path.exists() and not new_batch:
        log.info("Reusing existing sample %s (use --new-batch for a fresh, non-overlapping one)", out_path)
        return pd.read_excel(out_path, dtype={"upc": str})
    if new_batch and out_path.exists():
        used |= set(pd.read_excel(out_path, dtype={"upc": str})["upc"])

    uni = build_universe(load_catalog())
    # The used-UPC tracker only applies to --new-batch runs; a plain first run is always reproducible from the seed.
    exclude = used if new_batch else set()
    seed = config.RANDOM_SEED + (len(used) // max(config.SAMPLE_SIZE, 1) if new_batch else 0)
    sample = draw_sample(uni, config.SAMPLE_SIZE, seed,
                         exclude, config.EXCLUDE_SHARED_UPCS, config.REQUIRE_VALID_CHECKSUM, config.REPEAT_SAMPLE)
    for col, key in (("case_n", "case_n"), ("count", "count"), ("oz", "oz")):
        sizes = (sample["size"].fillna("") + " " + sample["size2"].fillna("") + " " + sample["product"].fillna(""))
        sample[col] = [parse_size(t)[key] for t in sizes]
    cols = ["upc", "sku", "brand", "product", "size", "size2", "category", "aph_price", "price_source",
            "source_catalog", "n_catalog_rows", "checksum_valid", "case_n", "count", "oz", "sample_seed"]
    sample = sample[cols]
    write_excel({"Sampled UPCs": sample}, out_path, text_cols=["upc", "sku"], money_cols=["aph_price"])
    _used_path().write_text(json.dumps(sorted(used | set(sample.upc)), indent=2))
    log.info("Sampled %d UPCs -> %s", len(sample), out_path)
    return sample
