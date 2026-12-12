"""Cross-check browser data against full numerical tables, not UI strings."""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("explorer_export", ROOT / "scripts/build_explorer.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ExplorerExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "site/data.json").read_text())

    def test_conditions_exact_checks_and_ranked_universe(self):
        self.assertEqual(len(self.data["conditions"]), 13)
        for condition in self.data["conditions"]:
            folder = exporter.RESULTS / condition["id"]
            exact = {r["bodyId"]: r for r in exporter.rows(folder / "selected_exact.csv")}
            targets = {r["bodyId"] for r in condition["targets"]}
            candidates = {r["bodyId"]: r for r in condition["candidates"]}
            self.assertFalse(targets.intersection(candidates))
            self.assertTrue(set(exporter.FEATURED) <= candidates.keys())
            self.assertAlmostEqual(sum(r["share_of_success"] for r in condition["targets"]), 1, places=9)
            self.assertAlmostEqual(sum(r["hit_probability"] for r in condition["targets"]), condition["summary"]["success_exact"], places=9)
            for body, row in exact.items():
                self.assertEqual(candidates[body]["effect_exact"], float(row["effect_exact"]))
            for candidate in candidates.values():
                self.assertLessEqual(candidate["ci_low"], candidate["effect_mc"])
                self.assertGreaterEqual(candidate["ci_high"], candidate["effect_mc"])

    def test_common_source_comparison_and_immutable_source_hashes(self):
        self.assertEqual({r["sources"] for r in self.data["common_sources"]}, {46291})
        self.assertEqual(len(self.data["common_sources"]), 30)
        for path, expected in self.data["source_sha256"].items():
            self.assertEqual(exporter.hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
