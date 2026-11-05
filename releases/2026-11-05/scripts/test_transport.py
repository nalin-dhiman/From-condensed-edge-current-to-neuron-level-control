#!/usr/bin/env python3
"""Check transport estimators against finite-path enumeration on small graphs.

Run from any directory with ``python neuroinformatics_analysis/scripts/test_transport.py``.
The tests do not read the connectome or change its tables.
"""
from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

import run_transport_analysis as transport


def example():
    # s=0, a=1, b=2, target=3, dead=4. Target output deliberately points
    # back to s, so stopping at the first target is tested rather than assumed.
    pre = np.array([0, 0, 1, 1, 1, 2, 3], dtype=np.int32)
    post = np.array([1, 2, 1, 3, 4, 3, 0], dtype=np.int32)
    weight = np.array([.6, .4, .5, .25, .25, 1., 1.])
    matrix = transport.weighted_transition(pre, post, weight, 5)
    mask = np.array([False, False, False, True, False])
    return matrix, mask


def enumerate_successes(matrix, target_mask, sources, horizon):
    """Enumerate paths independently of all production simulation routines."""
    successes = []

    def visit(path, probability):
        node = path[-1]
        if target_mask[node]:
            successes.append((tuple(path), probability))
            return
        if len(path) - 1 == horizon:
            return
        start, end = matrix.indptr[node:node + 2]
        for offset in range(start, end):
            nxt = int(matrix.indices[offset])
            visit(path + [nxt], probability * float(matrix.data[offset]))

    for source in sources:
        visit([int(source)], 1. / len(sources))
    return successes


def forward_backward_current(matrix, target_mask, sources, horizon):
    """Evaluate the displayed current equation for an independent identity check."""
    n = matrix.shape[0]
    backward = [target_mask.astype(float)]
    for _ in range(horizon):
        value = matrix @ backward[-1]
        value[target_mask] = 1.
        backward.append(value)
    occupancy = np.bincount(sources, minlength=n).astype(float) / len(sources)
    result = np.zeros((n, n))
    for step in range(horizon):
        occupancy[target_mask] = 0.
        result += occupancy[:, None] * matrix.toarray() * backward[horizon-step-1][None, :]
        occupancy = matrix.T @ occupancy
    return result


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix, cls.mask = example()
        cls.arrays = transport.walk_arrays(cls.matrix)
        cls.sources = np.array([0], dtype=np.int32)
        cls.horizons = np.array([1, 2, 3], dtype=np.int32)
        cls.walks = 250_000
        cls.result = transport.simulate(
            *cls.arrays, cls.mask, cls.sources,
            np.array([0, 1, 1, 2, -1], dtype=np.int32), 3,
            cls.horizons, cls.walks, 90851,
            np.array([-1, -1, -1, 0, -1], dtype=np.int32), 1,
        )

    def assert_mc(self, estimate, truth, sample_size, sigma=6.):
        # A generous fixed-seed bound guards logic errors without making
        # correctness depend on a nominal 95% interval covering every cell.
        tolerance = sigma * np.sqrt(max(truth * (1.-truth), 1e-12) / sample_size) + 2./sample_size
        self.assertLessEqual(abs(float(estimate) - truth), tolerance)

    def test_exact_horizon_and_intervention_values(self):
        self.assertAlmostEqual(transport.exact_hit(self.matrix, self.mask, 0, self.sources), 0.)
        self.assertAlmostEqual(transport.exact_hit(self.matrix, self.mask, 1, self.sources), 0.)
        self.assertAlmostEqual(transport.exact_hit(self.matrix, self.mask, 2, self.sources), .55)
        baseline = transport.exact_hit(self.matrix, self.mask, 3, self.sources)
        self.assertAlmostEqual(baseline, .625)
        blocked = transport.exact_hit(self.matrix, self.mask, 3, self.sources, blocked=1)
        self.assertAlmostEqual((baseline - blocked) / baseline, .36)
        surviving = self.matrix.toarray()
        surviving[1, :] = 0.
        surviving[:, 1] = 0.
        strengths = surviving.sum(axis=1)
        np.divide(surviving, strengths[:, None], out=surviving, where=strengths[:, None] > 0)
        after = transport.exact_hit(sparse.csr_matrix(surviving), self.mask, 3, self.sources)
        self.assertAlmostEqual(after, 1.)
        self.assertAlmostEqual((baseline-after)/baseline, -.6)
        # Removing a source loses its original probability; no source reweighting.
        uniform = np.arange(5, dtype=np.int32)
        expected = np.mean([1., 0., 1., 1., 0.])
        self.assertAlmostEqual(transport.exact_hit(sparse.csr_matrix(surviving), self.mask, 3, uniform), expected)

    def test_enumerated_current_factorization_and_recurrence(self):
        paths = enumerate_successes(self.matrix, self.mask, self.sources, 3)
        baseline = sum(weight for _, weight in paths)
        self.assertAlmostEqual(baseline, .625)
        enumerated = np.zeros((5, 5))
        visits = np.zeros(5)
        coverage = np.zeros(5)
        for path, weight in paths:
            for left, right in zip(path[:-1], path[1:]):
                enumerated[left, right] += weight
                visits[left] += weight
            for node in set(path[:-1]):
                coverage[node] += weight
        factored = forward_backward_current(self.matrix, self.mask, self.sources, 3)
        np.testing.assert_allclose(factored, enumerated, atol=1e-14)
        np.testing.assert_allclose(factored.sum(axis=1)/baseline, visits/baseline, atol=1e-14)
        self.assertAlmostEqual(visits[1]/baseline, .48)
        self.assertAlmostEqual(visits[2]/baseline, .64)
        self.assertAlmostEqual(coverage[1]/baseline, .36)
        self.assertGreater(visits[1], coverage[1])
        self.assertEqual(factored[3].sum(), 0.)

    def test_simulation_horizons_distinct_visits_types_and_endpoints(self):
        hits, nodes, types, endpoint_hits, endpoint_nodes, visits = self.result
        for row, expected in enumerate([0., .55, .625]):
            self.assert_mc(hits[row]/self.walks, expected, self.walks)
        self.assertTrue(np.all(np.diff(hits) >= 0))
        self.assertTrue(np.all(np.diff(nodes, axis=0) >= 0))
        self.assert_mc(nodes[2, 1]/hits[2], .36, hits[2])
        self.assert_mc(nodes[2, 2]/hits[2], .64, hits[2])
        self.assertLess(abs(visits[1]/hits[2] - .48), .01)
        self.assertEqual(int(nodes[:, 3].sum()), 0)
        self.assertEqual(int(nodes[:, 4].sum()), 0)
        self.assertEqual(int(visits[3]), 0)
        self.assertEqual(int(visits[4]), 0)
        # a and b share a type: every successful route hits that type once,
        # including routes which revisit a several times.
        np.testing.assert_array_equal(types[:, 1], hits)
        np.testing.assert_array_equal(endpoint_hits[:, 0], hits)
        np.testing.assert_array_equal(endpoint_nodes[:, 0, :], nodes)
        # Wilson intervals should remain valid probability intervals.
        low, high = transport.wilson(nodes[2], hits[2])
        self.assertTrue(np.all((low >= 0) & (high <= 1) & (low <= high)))
        self.assertTrue(low[1] - .01 <= .36 <= high[1] + .01)

    def test_target_initialization_and_dead_rows(self):
        args = (np.full(5, -1, dtype=np.int32), 0, np.array([0, 3], dtype=np.int32), 100, 6, np.full(5, -1, dtype=np.int32), 0)
        target_result = transport.simulate(*self.arrays, self.mask, np.array([3], dtype=np.int32), *args)
        np.testing.assert_array_equal(target_result[0], [100, 100])
        self.assertEqual(int(target_result[1].sum()), 0)
        dead_result = transport.simulate(*self.arrays, self.mask, np.array([4], dtype=np.int32), *args)
        self.assertEqual(int(dead_result[0].sum()), 0)
        self.assertEqual(transport.exact_hit(self.matrix, self.mask, 3, np.array([4])), 0.)

    def test_substochastic_row_preserves_failure_probability(self):
        # The unrepresented 0.7 must be lost, rather than renormalizing
        # the retained edge to probability one.
        matrix = sparse.csr_matrix(([.3], ([0], [1])), shape=(2, 2))
        mask = np.array([False, True])
        sources = np.array([0], dtype=np.int32)
        arrays = transport.walk_arrays(matrix)
        self.assertAlmostEqual(float(arrays[2][0]), .3)
        result = transport.simulate(
            *arrays, mask, sources, np.full(2, -1, dtype=np.int32), 0,
            np.array([1], dtype=np.int32), self.walks, 90855,
            np.full(2, -1, dtype=np.int32), 0,
        )
        self.assertAlmostEqual(transport.exact_hit(matrix, mask, 1, sources), .3)
        self.assert_mc(result[0][0]/self.walks, .3, self.walks)
        self.assertEqual(int(result[1][0, 0]), int(result[0][0]))
        self.assertEqual(int(result[1][0, 1]), 0)

    def test_graded_failures_and_union_coverage(self):
        probabilities = np.array([0., .25, .5, .75, 1.])
        hits, sums, _ = transport.simulate_graded(*self.arrays, self.mask, self.sources, probabilities, self.walks, 90853)
        measured = sums / hits
        self.assertTrue(np.all(np.diff(measured, axis=0) >= -1e-14))
        self.assertTrue(np.all(np.diff(measured, n=2, axis=0) <= 1e-14))
        self.assertEqual(float(measured[0].sum()), 0.)
        baseline = .4 + sum(.15 * .5**(k-1) for k in range(1, 50))
        for row, probability in enumerate(probabilities):
            truth = sum(.15 * .5**(k-1) * (1.-(1.-probability)**k) for k in range(1, 50)) / baseline
            self.assertLess(abs(measured[row, 1] - truth), .01)
        ranks = np.array([3, 1, 2, -1, -1], dtype=np.int32)
        hits, counts, single, pairs, ordered, marginals = transport.simulate_cumulative(*self.arrays, self.mask, self.sources, ranks, np.array([1, 2, 3], dtype=np.int32), self.walks, 90854)
        self.assert_mc(counts[0]/hits, .3/.7, hits)
        np.testing.assert_array_equal(counts[1:], [hits, hits])
        self.assertEqual(int(pairs[0, 1]), 0)
        self.assertEqual(int(single[0]+single[1]), int(hits))
        np.testing.assert_array_equal(marginals[:20], single)
        self.assertEqual(int(ordered[0, 1]), 0)
        # A second graph has complete route overlap: adding b to a's block
        # cannot lose a route a second time.
        chain = sparse.csr_matrix(([1., 1., 1.], ([0, 1, 2], [1, 2, 3])), shape=(4, 4))
        result = transport.simulate_cumulative(*transport.walk_arrays(chain), np.array([False, False, False, True]), self.sources, np.array([3, 1, 2, -1], dtype=np.int32), np.array([1, 2], dtype=np.int32), 100, 8)
        np.testing.assert_array_equal(result[1], [100, 100])
        self.assertEqual(int(result[3][0, 1]), 100)
        self.assertEqual(int(result[4][0, 1]), 100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
