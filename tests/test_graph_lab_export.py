"""Check browser graph data independently against the complete CNS matrix."""
import importlib.util
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("graph_export", ROOT / "scripts" / "export_graph_lab.py")
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


class SnapshotChecks(unittest.TestCase):
    def test_snapshot_structure_and_source_hashes(self):
        payload = json.loads(EXPORT.SNAPSHOT.read_text())
        EXPORT.validate_snapshot(payload)
        self.assertEqual(EXPORT.SNAPSHOT.read_text(), EXPORT.serialize(payload))
        for graph in payload["datasets"]:
            self.assertEqual(graph["content_sha256"], EXPORT.content_sha256(graph["nodes"], graph["edges"]))
        # An altered denominator must invalidate the snapshot even if all source
        # provenance hashes are unchanged.
        payload["datasets"][0]["nodes"][0]["outStrength"] += 1
        with self.assertRaisesRegex(ValueError, "content fingerprint"):
            EXPORT.validate_snapshot(payload, verify_sources=False)

    def test_check_needs_no_scientific_packages(self):
        # -S excludes site-packages, including pandas, SciPy and NumPy.
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/export_graph_lab.py"), "--check"],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified", result.stdout)

    def test_context_color_metadata_integrity_and_coordinate_only_compatibility(self):
        payload = json.loads(EXPORT.SNAPSHOT.read_text())
        # A valid but misplaced class is caught even if its frequency is unchanged.
        context = payload["context"]
        other = next(i for i, value in enumerate(context["classes"])
                     if value != context["classes"][0])
        context["classes"][0], context["classes"][other] = (
            context["classes"][other], context["classes"][0])
        with self.assertRaisesRegex(ValueError, "Context content fingerprint"):
            EXPORT.validate_snapshot(payload, verify_sources=False)
        payload = json.loads(EXPORT.SNAPSHOT.read_text())
        for field in ("classes", "classCounts", "content_sha256"):
            payload["context"].pop(field)
        EXPORT.validate_snapshot(payload, verify_sources=False)


try:
    import numpy as np
    import pandas as pd
    from scipy import sparse
    SCIENTIFIC_PACKAGES = True
except ImportError:
    SCIENTIFIC_PACKAGES = False


@unittest.skipUnless(SCIENTIFIC_PACKAGES, "Regeneration checks require pandas, NumPy and SciPy")
class MatrixChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads(EXPORT.SNAPSHOT.read_text())
        cls.nodes = pd.read_parquet(EXPORT.GRAPH / "nodes.parquet")
        cls.matrix = sparse.load_npz(EXPORT.GRAPH / "weights.npz").tocsr()
        cls.ids = cls.nodes.bodyId.astype(str).tolist()
        cls.index = {body: i for i, body in enumerate(cls.ids)}

    def test_every_induced_edge_and_no_invented_edges(self):
        for graph in self.payload["datasets"]:
            with self.subTest(graph=graph["id"]):
                original_indices = [self.index[node["id"]] for node in graph["nodes"]]
                self.assertEqual(original_indices, sorted(original_indices))
                expected = self.matrix[original_indices, :][:, original_indices].toarray()
                actual = np.zeros(expected.shape, dtype=np.int64)
                for source, target, count in graph["edges"]:
                    actual[source, target] = count
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(len(graph["edges"]), np.count_nonzero(expected))

    def test_output_denominators_are_full_cns_rows(self):
        row_sums = np.asarray(self.matrix.sum(axis=1)).ravel()
        column_sums = np.asarray(self.matrix.sum(axis=0)).ravel()
        for graph in self.payload["datasets"]:
            retained = [0] * len(graph["nodes"])
            for source, _, count in graph["edges"]:
                retained[source] += count
            for local, node in enumerate(graph["nodes"]):
                i = self.index[node["id"]]
                self.assertEqual(node["outStrength"], row_sums[i])
                self.assertEqual(node["inStrength"], column_sums[i])
                self.assertLessEqual(retained[local], row_sums[i])
            # Every preset includes outputs across its selected boundary.
            self.assertTrue(any(retained[i] < node["outStrength"]
                                for i, node in enumerate(graph["nodes"])))

    def test_presets_and_deterministic_partner_selection(self):
        fixed_targets = [row["bodyId"] for row in EXPORT.read_rows(EXPORT.RESULT / "per_target.csv")]
        lc4_ids = set(self.nodes.loc[self.nodes.cell_type.eq("LC4"), "bodyId"].astype(str))
        self.assertEqual(len(lc4_ids), 126)
        rank_rows = EXPORT.read_rows(EXPORT.RESULT / "all_neurons.csv.gz")
        ranked = sorted((r for r in rank_rows if r.get("rank_mc")),
                        key=lambda r: (float(r["rank_mc"]), int(r["bodyId"])))
        top20 = [row["bodyId"] for row in ranked[:20]]
        for graph in self.payload["datasets"]:
            with self.subTest(graph=graph["id"]):
                anchors = {"lc4": lc4_ids, "featured": set(EXPORT.FEATURED),
                           "interception": set(top20)}[graph["id"]]
                targets = EXPORT.LC4_TARGETS if graph["id"] == "lc4" else fixed_targets
                self.assertEqual(graph["defaultTargets"], targets)
                if graph["id"] == "lc4":
                    self.assertEqual(set(graph["defaultSources"]), lc4_ids)
                seed_ids = anchors | set(targets)
                seed_indices = sorted(self.index[body] for body in seed_ids)
                score = np.asarray(self.matrix[seed_indices, :].sum(axis=0)).ravel()
                score += np.asarray(self.matrix[:, seed_indices].sum(axis=1)).ravel()
                order = np.lexsort((self.nodes.bodyId.to_numpy(), -score))
                selected = set(seed_indices)
                for i in order:
                    if len(selected) == EXPORT.MAX_NODES:
                        break
                    if score[i] > 0:
                        selected.add(int(i))
                self.assertEqual([node["id"] for node in graph["nodes"]],
                                 [self.ids[i] for i in sorted(selected)])
                self.assertFalse(set(graph["defaultSources"]) & set(targets))

    def test_soma_locations_are_original_and_missing_locations_retained(self):
        missing = 0
        for graph in self.payload["datasets"]:
            for node in graph["nodes"]:
                raw = self.nodes.iloc[self.index[node["id"]]].soma_location
                expected = None if raw is None else json.loads(raw)
                self.assertEqual(node["position"], expected)
                missing += expected is None
        self.assertGreater(missing, 0, "At least one selected coordinate-free neuron must remain")
        located = [(body, json.loads(raw), EXPORT.text(neuron_class) or "unknown")
                   for body, raw, neuron_class in
                   zip(self.ids, self.nodes.soma_location, self.nodes.superclass) if raw is not None]
        import hashlib
        located.sort(key=lambda pair: hashlib.sha256(pair[0].encode()).digest())
        selected = located[:EXPORT.CONTEXT_POINTS]
        self.assertEqual(self.payload["context"]["points"],
                         [point for _, point, _ in selected])
        self.assertEqual(self.payload["context"]["classes"],
                         [neuron_class for _, _, neuron_class in selected])
        self.assertEqual(self.payload["context"]["classCounts"],
                         dict(Counter(neuron_class for _, _, neuron_class in selected)))
        self.assertEqual(self.payload["context"]["totalLocated"], len(located))


if __name__ == "__main__":
    unittest.main()
