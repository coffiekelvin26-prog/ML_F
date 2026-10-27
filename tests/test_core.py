"""Run with:  python -m unittest discover -s tests -v   (pytest also works)"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import (discrepancy, gtin_checksum_valid, normalize_store, normalize_upc, parse_price,
                       parse_size, same_product_code)
from src.sample_upcs import draw_sample
from src.scraper import parse_upcitemdb_html, parse_upcitemdb_api, _status_from_structure
from src.match_products import match_product
from src.clean_data import clean_offers


class TestUPC(unittest.TestCase):
    def test_leading_zeros_preserved(self):
        self.assertEqual(normalize_upc("036000291452"), "036000291452")
        self.assertEqual(normalize_upc(" 0360-0029 1452 "), "036000291452")

    def test_lost_zero_is_rejected_not_repaired(self):
        self.assertIsNone(normalize_upc(36000291452))          # 11 digits: do not guess
        self.assertEqual(normalize_upc("036000291452.0"), "036000291452")

    def test_garbage(self):
        for bad in (None, "", "abc", float("nan"), "12345", "1234567890123456"):
            self.assertIsNone(normalize_upc(bad))

    def test_checksum_and_equivalence(self):
        self.assertTrue(gtin_checksum_valid("036000291452"))
        self.assertFalse(gtin_checksum_valid("036000291453"))
        self.assertTrue(same_product_code("036000291452", "0036000291452"))
        self.assertFalse(same_product_code("036000291452", "036000291469"))


class TestPrice(unittest.TestCase):
    def check(self, raw, value, cur, status="ok", hint=None):
        p = parse_price(raw, hint)
        self.assertEqual((p["value"], p["currency"], p["status"]), (value, cur, status), raw)

    def test_formats(self):
        self.check("$1,299.99", 1299.99, "USD")           # old script returned 1.0 here
        self.check("US $18.99", 18.99, "USD")
        self.check("£9.99", 9.99, "GBP")
        self.check("EUR 16,13", 16.13, "EUR")
        self.check("1.299,99 €", 1299.99, "EUR")
        self.check("CA$5.49", 5.49, "CAD")
        self.check("12.99", 12.99, None)
        self.check("12.99", 12.99, "USD", hint="USD")

    def test_unsafe_inputs(self):
        self.check("$5 - $7", None, "USD", "ambiguous")
        self.check("$0.34/each", None, None, "unit_price")
        self.check(None, None, None, "missing")
        self.check("N/A", None, None, "missing")
        self.check("call for price", None, None, "unparsed")

    def test_original_preserved(self):
        self.assertEqual(parse_price("US $18.99")["raw"], "US $18.99")


class TestSizeAndStore(unittest.TestCase):
    def test_size(self):
        s = parse_size("8 Oz (Case of 12)")
        self.assertEqual((s["case_n"], s["oz"]), (12, 8.0))
        self.assertEqual(parse_size("60 Veg Caps")["count"], 60)
        self.assertAlmostEqual(parse_size("140 Grams")["oz"], 4.939, places=2)
        self.assertEqual(parse_size(None), {"case_n": None, "count": None, "oz": None})

    def test_store_not_merged_wrongly(self):
        a, b, c = normalize_store("eBay UK Used"), normalize_store("eBay US Used"), normalize_store("eBay.com")
        self.assertEqual((a["store"], a["market"], a["condition"]), ("eBay", "UK", "used"))
        self.assertEqual((b["store"], b["market"], b["condition"]), ("eBay", "US", "used"))
        self.assertEqual((c["store"], c["market"], c["condition"]), ("eBay", "US", "new"))
        self.assertEqual(normalize_store("Wal-Mart.com")["store"], "Walmart")
        self.assertEqual(normalize_store("Walmart Marketplace")["store"], "Walmart Marketplace")


class TestSampling(unittest.TestCase):
    def universe(self):
        n = 300
        return pd.DataFrame({"upc": [f"{i:012d}" for i in range(n)], "n_catalog_rows": [2 if i % 50 == 0 else 1 for i in range(n)],
                             "checksum_valid": [i % 7 != 0 for i in range(n)]})

    def test_reproducible_unique_and_filtered(self):
        u = self.universe()
        a = draw_sample(u, 100, 42, set(), True, True, False)
        b = draw_sample(u, 100, 42, set(), True, True, False)
        self.assertEqual(list(a.upc), list(b.upc))
        self.assertEqual(a.upc.nunique(), 100)
        self.assertTrue((a.n_catalog_rows == 1).all() and a.checksum_valid.all())
        self.assertNotEqual(list(a.upc), list(draw_sample(u, 100, 7, set(), True, True, False).upc))

    def test_used_excluded_unless_repeat(self):
        u = self.universe()
        first = draw_sample(u, 100, 42, set(), True, True, False)
        nxt = draw_sample(u, 100, 42, set(first.upc), True, True, False)
        self.assertFalse(set(first.upc) & set(nxt.upc))
        again = draw_sample(u, 100, 42, set(first.upc), True, True, True)
        self.assertEqual(list(again.upc), list(first.upc))

    def test_fewer_than_requested(self):
        self.assertLess(len(draw_sample(self.universe().head(30), 100, 1, set(), False, False, False)), 100)


MOCK_HTML = """<html><body><h1>Acme Herbal Tea 16 ct</h1><table>
<tr><th>Store</th><th>Name</th><th>Price</th></tr>
<tr><td>Walmart</td><td><a href="https://x.test/w">Acme Tea</a></td><td>$5.99</td></tr>
<tr><td>eBay UK Used</td><td><a href="https://x.test/e">Acme Tea</a></td><td>£3.00</td></tr></table></body></html>"""


class TestScraperParsing(unittest.TestCase):
    """Markup here is a MOCK - the live page layout must still be confirmed on a machine with internet."""

    def test_offers_found(self):
        r = parse_upcitemdb_html(MOCK_HTML)
        self.assertEqual(len(r["offers"]), 2)
        self.assertEqual(r["offers"][0]["link"], "https://x.test/w")
        self.assertEqual(_status_from_structure(r), "ok_offers")

    def test_no_offers_is_not_a_failure(self):
        r = parse_upcitemdb_html("<html><body><h1>Acme Tea</h1><p>No offers.</p></body></html>")
        self.assertEqual(_status_from_structure(r), "ok_no_offers")

    def test_unknown_layout_is_parse_failed_not_no_offers(self):
        r = parse_upcitemdb_html("<html><body><div>something else entirely</div></body></html>")
        self.assertEqual(_status_from_structure(r), "parse_failed")

    def test_api_payload(self):
        r = parse_upcitemdb_api({"items": [{"title": "T", "offers": [{"merchant": "Walmart", "price": 5.99, "currency": "USD"}]}]})
        self.assertEqual(r["offers"][0]["price_raw"], "5.99")
        self.assertEqual(_status_from_structure(parse_upcitemdb_api({"items": []})), "not_found")


class TestMatchAndClean(unittest.TestCase):
    def test_nan_sizes_do_not_cause_mismatch(self):
        row = {"brand": "Acme", "product": "Herbal Tea", "case_n": np.nan, "count": np.nan, "oz": np.nan}
        m = match_product(row, "Acme Herbal Tea 16 ct")
        self.assertEqual((m["match_confidence"], m["pack_relation"]), ("high", "same"))

    def test_case_vs_single_is_per_unit_and_medium_or_better(self):
        row = {"brand": "Acme", "product": "Herbal Tea", "case_n": 6, "count": None, "oz": None}
        m = match_product(row, "Acme Herbal Tea")
        self.assertEqual((m["pack_relation"], m["price_divisor"]), ("catalog_case_vs_web_single", 6))

    def test_different_pack_sizes_are_low_confidence(self):
        row = {"brand": "Acme", "product": "Herbal Tea", "case_n": None, "count": 60, "oz": None}
        self.assertEqual(match_product(row, "Acme Herbal Tea 120 ct")["match_confidence"], "low")

    def test_cleaning_excludes_used_foreign_and_outliers(self):
        rows = [("u1", "Walmart", "$10.00"), ("u1", "Amazon", "$10.50"), ("u1", "Target", "$9.80"),
                ("u1", "Vitacost", "$10.20"), ("u1", "iHerb", "$99.00"),            # outlier
                ("u1", "eBay US Used", "$4.00"), ("u1", "eBay UK", "£8.00"), ("u1", "Walmart", "$10.00")]  # last = duplicate
        raw = pd.DataFrame(rows, columns=["upc", "store_raw", "price_raw"]).assign(
            currency_raw=None, condition_raw=None, link=None)
        out = clean_offers(raw).set_index(["store_raw", "price_raw"])
        self.assertEqual(len(out), 7)                                                # duplicate removed
        self.assertEqual(int(out["is_comparable"].sum()), 4)
        self.assertIn("condition_used", out.loc[("eBay US Used", "$4.00"), "exclusion_reasons"])
        self.assertIn("currency_GBP", out.loc[("eBay UK", "£8.00"), "exclusion_reasons"])
        self.assertEqual(out.loc[("iHerb", "$99.00"), "exclusion_reasons"], "outlier_vs_product_median")


class TestDiscrepancy(unittest.TestCase):
    def test_statuses(self):
        self.assertEqual(discrepancy(12.0, 10.0, 10)[2], "Review — above reference")
        self.assertEqual(discrepancy(8.9, 10.0, 10)[2], "Review — below reference")
        self.assertEqual(discrepancy(10.5, 10.0, 10)[2], "Normal")
        d, pct, _ = discrepancy(12.0, 10.0, 10)
        self.assertAlmostEqual(d, 2.0); self.assertAlmostEqual(pct, 20.0)
        self.assertEqual(discrepancy(5.0, 0, 10)[2], "Prediction unavailable")
        self.assertEqual(discrepancy(float("nan"), 10, 10)[2], "Prediction unavailable")


if __name__ == "__main__":
    unittest.main()
