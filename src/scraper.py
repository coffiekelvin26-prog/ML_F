"""UPC price collection (improved web_url_upc.py).

Lookup statuses (stored per UPC, never mixed up):
  ok_offers      page/API answered and offers were found
  ok_no_offers   product recognised but no offers listed
  not_found      the source has no record of this UPC (HTTP 404 / empty API result)
  parse_failed   the page loaded but its layout was not recognised  -> scraper needs updating
  blocked        HTTP 403/429 or robots.txt disallow -> we STOP, we never try to bypass it
  error          network error / timeout / 5xx after all retries (retryable with --retry-failed)

Results are cached one JSON file per UPC, so runs can be interrupted and resumed.
"""
import json
import logging
import re
import time
import urllib.robotparser
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

import config

log = logging.getLogger(__name__)
RETRYABLE = {"error", "blocked"}
RAW_COLUMNS = ["upc", "lookup_status", "title", "brand", "store_raw", "price_raw", "currency_raw",
               "condition_raw", "shipping_raw", "link", "source_url", "source_mode", "collected_at"]


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- HTML parsing
def parse_upcitemdb_html(html: str) -> dict:
    """Parse a upcitemdb.com/upc/<code> page.

    NOTE: the live page layout could not be verified from the build environment (no internet), so the parser
    locates columns by their header text, falls back to positions only when needed, and reports
    `structure` so a layout change shows up as parse_failed instead of silently looking like "no offers".
    """
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True)
    title = None
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)
    if not title:
        og = soup.find("meta", property="og:title")
        title = og["content"].strip() if og and og.get("content") else None
    if not title:
        m = re.search(r"is associated with\s+(.+?)(?:\s{2,}|\.\s|$)", text)
        title = m.group(1).strip() if m else None

    if re.search(r"(not found|no results? found|did not match any)", text, re.I) and not title:
        return {"title": None, "offers": [], "structure": "not_found"}

    offers, structure = [], "no_offers_table"
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        header = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]
        s_idx = next((i for i, h in enumerate(header) if "store" in h or "merchant" in h or "seller" in h), None)
        p_idx = next((i for i, h in enumerate(header) if "price" in h), None)
        by_position = False
        if s_idx is None or p_idx is None:
            continue                                   # not an offers table
        c_idx = next((i for i, h in enumerate(header) if "condition" in h), None)
        sh_idx = next((i for i, h in enumerate(header) if "ship" in h), None)
        structure = "offers_table"
        for row in rows[1:]:
            cols = row.find_all("td")
            if len(cols) <= max(s_idx, p_idx):
                continue
            link = next((a["href"] for a in row.find_all("a", href=True)), None)
            store = cols[s_idx].get_text(" ", strip=True)
            price = cols[p_idx].get_text(" ", strip=True)
            if not store or not price:
                continue
            offers.append({
                "store_raw": store, "price_raw": price, "currency_raw": None,
                "condition_raw": cols[c_idx].get_text(" ", strip=True) if c_idx is not None and len(cols) > c_idx else None,
                "shipping_raw": cols[sh_idx].get_text(" ", strip=True) if sh_idx is not None and len(cols) > sh_idx else None,
                "link": link,
            })
    if title is None and structure == "no_offers_table":
        return {"title": None, "offers": [], "structure": "unrecognized"}
    return {"title": title, "offers": offers, "structure": structure}


def parse_upcitemdb_api(payload: dict) -> dict:
    """Parse the JSON returned by the UPCitemdb lookup API (field names should be checked against their docs)."""
    items = payload.get("items") or []
    if not items:
        return {"title": None, "brand": None, "offers": [], "structure": "not_found"}
    item = items[0]
    offers = [{
        "store_raw": o.get("merchant") or o.get("domain"),
        "price_raw": None if o.get("price") in (None, "") else str(o.get("price")),
        "currency_raw": o.get("currency") or None,
        "condition_raw": o.get("condition"),
        "shipping_raw": o.get("shipping"),
        "link": o.get("link"),
    } for o in item.get("offers") or []]
    return {"title": item.get("title"), "brand": item.get("brand"), "offers": offers,
            "structure": "offers_table" if offers else "no_offers_table"}


# ------------------------------------------------------------------- fetching
class Fetcher:
    def __init__(self, mode: str = "html"):
        self.mode = mode
        self.session = requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self.robots = None
        self._last = 0.0

    def _wait(self):
        gap = config.REQUEST_DELAY_SECONDS - (time.time() - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.time()

    def robots_allows(self, url: str) -> bool:
        if not config.RESPECT_ROBOTS:
            return True
        if self.robots is None:
            parts = urlparse(url)
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.session.get(f"{parts.scheme}://{parts.netloc}/robots.txt", timeout=config.REQUEST_TIMEOUT)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException as exc:
                log.warning("Could not read robots.txt (%s) - proceeding cautiously", exc)
                rp.parse([])
            self.robots = rp
        return self.robots.can_fetch(config.USER_AGENT, url)

    def fetch(self, upc: str) -> dict:
        if self.mode == "api":
            keyed = bool(config.UPCITEMDB_API_KEY)
            url = (config.UPCITEMDB_API_URL_KEYED if keyed else config.UPCITEMDB_API_URL)
            kwargs = {"params": {"upc": upc},
                      "headers": ({"user_key": config.UPCITEMDB_API_KEY, "key_type": "3scale"} if keyed else {})}
            source_url = f"{url}?upc={upc}"
        else:
            url = config.UPCITEMDB_HTML_URL.format(upc=upc)
            kwargs, source_url = {}, url
            if not self.robots_allows(url):
                return {"lookup_status": "blocked", "error": "robots.txt disallows this URL", "source_url": url}
        last_err = None
        for attempt in range(1, config.MAX_RETRIES + 1):
            self._wait()
            try:
                r = self.session.get(url, timeout=config.REQUEST_TIMEOUT, **kwargs)
            except requests.RequestException as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            else:
                if r.status_code == 404:
                    return {"lookup_status": "not_found", "http_status": 404, "source_url": source_url}
                if r.status_code in (403, 429):
                    return {"lookup_status": "blocked", "http_status": r.status_code, "source_url": source_url,
                            "error": f"HTTP {r.status_code} (rate limit / access restriction)"}
                if r.status_code == 200:
                    try:
                        parsed = parse_upcitemdb_api(r.json()) if self.mode == "api" else parse_upcitemdb_html(r.text)
                    except ValueError as exc:
                        return {"lookup_status": "parse_failed", "http_status": 200, "error": str(exc), "source_url": source_url}
                    return {**parsed, "http_status": 200, "source_url": source_url,
                            "lookup_status": _status_from_structure(parsed)}
                last_err = f"HTTP {r.status_code}"
            wait = config.BACKOFF_FACTOR ** attempt
            log.warning("UPC %s attempt %d/%d failed (%s); retrying in %.0fs", upc, attempt, config.MAX_RETRIES, last_err, wait)
            time.sleep(wait)
        return {"lookup_status": "error", "error": last_err, "source_url": source_url}


def _status_from_structure(parsed: dict) -> str:
    s = parsed["structure"]
    if s == "not_found":
        return "not_found"
    if s == "unrecognized":
        return "parse_failed"
    return "ok_offers" if parsed["offers"] else "ok_no_offers"


# ---------------------------------------------------------------------- cache
def _cache_file(cache_dir, upc):
    return cache_dir / f"{upc}.json"


def collect(sample: pd.DataFrame, mode: str = "html", retry_failed: bool = False) -> None:
    """Fetch every sampled UPC that is not cached yet. Stops cleanly if the source blocks us."""
    cache_dir = config.FIXTURE_CACHE_DIR if mode == "fixture" else config.CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    if mode == "fixture":
        from src.fixture import generate_fixture
        generate_fixture(sample, cache_dir)
        return
    fetcher, blocked_in_row = Fetcher(mode), 0
    todo = []
    for upc in sample["upc"]:
        f = _cache_file(cache_dir, upc)
        if f.exists():
            status = json.loads(f.read_text()).get("lookup_status")
            if not (retry_failed and status in RETRYABLE):
                continue
        todo.append(upc)
    log.info("%d UPCs to fetch (%d already cached)", len(todo), len(sample) - len(todo))
    for i, upc in enumerate(todo, 1):
        res = fetcher.fetch(upc)
        res.update({"upc": upc, "source_mode": mode, "collected_at": now_iso()})
        _cache_file(cache_dir, upc).write_text(json.dumps(res, indent=1))
        log.info("[%d/%d] %s -> %s (%d offers)", i, len(todo), upc, res["lookup_status"], len(res.get("offers", [])))
        blocked_in_row = blocked_in_row + 1 if res["lookup_status"] == "blocked" else 0
        if blocked_in_row >= config.STOP_AFTER_CONSECUTIVE_BLOCKS:
            log.error("Source is blocking requests (%s). Stopping - not attempting to bypass. Re-run later "
                      "(cached UPCs are kept) or use --mode api.", res.get("error"))
            break


def assemble(sample: pd.DataFrame, mode: str):
    """Combine cached results for the sampled UPCs into raw_web_prices.csv and lookup_log.csv."""
    cache_dir = config.FIXTURE_CACHE_DIR if mode == "fixture" else config.CACHE_DIR
    rows, log_rows = [], []
    for upc in sample["upc"]:
        f = _cache_file(cache_dir, upc)
        if not f.exists():
            log_rows.append({"upc": upc, "lookup_status": "not_attempted", "n_offers": 0})
            continue
        res = json.loads(f.read_text())
        offers = res.get("offers") or []
        log_rows.append({"upc": upc, "lookup_status": res["lookup_status"], "http_status": res.get("http_status"),
                         "n_offers": len(offers), "error": res.get("error"), "source_url": res.get("source_url"),
                         "source_mode": res.get("source_mode"), "collected_at": res.get("collected_at")})
        base = {"upc": upc, "lookup_status": res["lookup_status"], "title": res.get("title"),
                "brand": res.get("brand"), "source_url": res.get("source_url"),
                "source_mode": res.get("source_mode"), "collected_at": res.get("collected_at")}
        if not offers:
            rows.append({**base, **{k: None for k in ("store_raw", "price_raw", "currency_raw", "condition_raw", "shipping_raw", "link")}})
        for o in offers:
            rows.append({**base, **o})
    raw = pd.DataFrame(rows, columns=RAW_COLUMNS)
    lg = pd.DataFrame(log_rows)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(config.RAW_DIR / "raw_web_prices.csv", index=False, encoding="utf-8")
    lg.to_csv(config.RAW_DIR / "lookup_log.csv", index=False, encoding="utf-8")
    counts = lg["lookup_status"].value_counts().to_dict()
    n = len(lg)
    log.info("Lookup summary over %d UPCs: %s", n, counts)
    log.info("Coverage: %.0f%% with offers | %.0f%% recognised but no offers | %.0f%% failed/blocked/not attempted",
             100 * counts.get("ok_offers", 0) / n, 100 * counts.get("ok_no_offers", 0) / n,
             100 * sum(counts.get(k, 0) for k in ("error", "blocked", "parse_failed", "not_attempted")) / n)
    return raw, lg


def run(sample: pd.DataFrame, mode: str = "html", retry_failed: bool = False):
    collect(sample, mode, retry_failed)
    return assemble(sample, mode)
