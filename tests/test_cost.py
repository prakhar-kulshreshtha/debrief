import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from debrief.cost import PriceTable, call_cost, load_prices
from debrief.model import ApiCall, Usage

FIXTURE = Path(__file__).parent / "fixtures" / "prices.json"
U = Usage(input=1000, output=500, cache_write_5m=2000, cache_write_1h=3000, cache_read=10000)


class CallCostTest(unittest.TestCase):
    def setUp(self):
        self.table = load_prices(FIXTURE)

    def cost(self, u, model="m-test", **kw):
        return call_cost(ApiCall("x", model, 0.0, u, **kw), self.table)

    def test_base_cost(self):
        self.assertAlmostEqual(self.cost(U), 0.026)

    def test_fast_mode(self):
        self.assertAlmostEqual(self.cost(U, speed="fast"), 0.052)

    def test_fast_without_a_fast_block_uses_base_rates(self):
        self.assertAlmostEqual(self.cost(U, model="m-test-mini", speed="fast"), 0.013)

    def test_inference_geo_us(self):
        self.assertAlmostEqual(self.cost(U, inference_geo="us"), 0.0286)

    def test_unlisted_geo_and_tier_change_nothing(self):
        self.assertAlmostEqual(self.cost(U, inference_geo="global", service_tier="standard"), 0.026)

    def test_batch_tier(self):
        self.assertAlmostEqual(self.cost(U, service_tier="batch"), 0.013)

    def test_web_search_adds_per_request(self):
        self.assertAlmostEqual(self.cost(Usage(web_search=3)), 0.03)

    def test_web_search_is_not_scaled_by_modifiers(self):
        self.assertAlmostEqual(self.cost(Usage(web_search=3), service_tier="batch"), 0.03)

    def test_tier_above_prompt_threshold(self):
        self.assertAlmostEqual(self.cost(Usage(input=150000, output=1000)), 0.775)

    def test_tier_is_not_applied_at_the_threshold(self):
        self.assertAlmostEqual(self.cost(Usage(input=100000)), 0.2)

    def test_tier_counts_cached_prompt_tokens(self):
        self.assertAlmostEqual(self.cost(Usage(input=10, cache_read=120000)), (10 * 5.0 + 120000 * 0.5) / 1e6)

    def test_entry_matches_its_id_with_a_date_or_context_suffix(self):
        million = Usage(input=1000000)
        for model in ("m-test-mini", "m-test-mini-20260101", "m-test-mini[1m]", "m-test-mini-20260101[1m]"):
            self.assertAlmostEqual(self.cost(million, model=model), 1.0, msg=model)
        self.assertAlmostEqual(self.cost(million, model="m-test-20260101"), 5.0)   # above the tier threshold

    def test_a_similar_id_is_not_priced_by_guess(self):
        for model in ("m-test-1", "m-test2", "m-testing", "m-test-2026010", "m-test-mini-2", "x-m-test", ""):
            self.assertIsNone(self.cost(U, model=model), msg=model)

    def test_unknown_model_is_none(self):
        self.assertIsNone(call_cost(ApiCall("x", "mystery-9", 0.0, U), self.table))

    def test_zero_usage_costs_nothing(self):
        self.assertEqual(self.cost(Usage()), 0.0)


class LoadPricesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)

    def write(self, path, as_of):
        table = json.loads(FIXTURE.read_text())
        table["as_of"] = as_of
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table))
        return path

    def env(self, **extra):
        clean = {k: v for k, v in os.environ.items() if k != "DEBRIEF_PRICING"}
        clean.update(HOME=str(self.home), **extra)
        return mock.patch.dict(os.environ, clean, clear=True)

    def test_bundled_table_is_sane(self):
        with self.env():
            t = load_prices()
        self.assertIsInstance(t, PriceTable)
        self.assertTrue(t.models)
        for m in t.models:
            self.assertLess(m["cache_read"], m["input"])
            self.assertLess(m["input"], m["output"])
            self.assertLess(m["cache_write_5m"], m["cache_write_1h"])
        self.assertTrue(t.as_of and t.source.startswith("https://"))

    def test_explicit_path_beats_everything(self):
        explicit = self.write(self.home / "explicit.json", "explicit")
        env_file = self.write(self.home / "env.json", "env")
        self.write(self.home / ".config" / "debrief" / "pricing.json", "user")
        with self.env(DEBRIEF_PRICING=str(env_file)):
            self.assertEqual(load_prices(explicit).as_of, "explicit")

    def test_environment_variable_beats_the_user_file(self):
        env_file = self.write(self.home / "env.json", "env")
        self.write(self.home / ".config" / "debrief" / "pricing.json", "user")
        with self.env(DEBRIEF_PRICING=str(env_file)):
            self.assertEqual(load_prices().as_of, "env")

    def test_user_file_beats_the_bundled_table(self):
        self.write(self.home / ".config" / "debrief" / "pricing.json", "user")
        with self.env():
            table = load_prices()
        self.assertEqual(table.as_of, "user")
        self.assertTrue(table.path.endswith("pricing.json"))

    def test_a_broken_price_file_says_which_file(self):
        bad = self.home / "bad.json"
        bad.write_text("{not json")
        with self.assertRaises(ValueError) as cm:
            load_prices(bad)
        self.assertIn("bad.json", str(cm.exception))

    def test_a_model_entry_missing_a_rate_is_rejected(self):
        bad = self.home / "bad.json"
        bad.write_text(json.dumps({"as_of": "x", "source": "y", "models": [{"match": "m", "input": 1.0}]}))
        with self.assertRaises(ValueError) as cm:
            load_prices(bad)
        self.assertIn("output", str(cm.exception))

    def test_a_named_file_that_is_missing_is_an_error(self):
        with self.assertRaises(ValueError):
            load_prices(self.home / "missing.json")


if __name__ == "__main__":
    unittest.main()
