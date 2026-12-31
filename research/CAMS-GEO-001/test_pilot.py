"""Regression tests for direction, calendar alignment and reproducibility."""
import csv
from itertools import permutations, product
import unittest
from unittest.mock import patch
import numpy as np

import figure
import pilot as p
from prepare import ROOT


class Tests(unittest.TestCase):
    def setUp(self):
        self.s = p.read_stress()
        self.flow = self.s[:, :, p.NODES.index('Flow')]
        self.dates = p.ORIGINS
        self.w = p.network(self.dates, p.trade())
        self.values = p.variables(self.flow, self.dates, self.w)

    def test_orientation_and_snapshot_date(self):
        np.testing.assert_allclose(self.w[0, 3], [0, 0, .590, 0])
        np.testing.assert_allclose(self.w[19, 2], [.629, 1.926, 0, 0])
        np.testing.assert_allclose(self.w[20, 2], [.570, 2.370, 0, 0])
        np.testing.assert_allclose(np.diagonal(self.w, axis1=1, axis2=2), 0)
        # In 2001 US Flow Stress rose 1.0, Russia fell 0.6 and Iran fell 0.2.
        # The USA accounts for 9.94% of China's imports in the 2000 snapshot.
        self.assertAlmostEqual(self.values[3][0, 1], .994*(1 - (1-.6-.2)/3))
        np.testing.assert_allclose(p.exposure(np.ones((24, 4)), self.w), 0)
        self.assertEqual(self.values[2].shape, (24, 4))

    def test_fixed_effects_against_indicator_matrix(self):
        level, own, target, x = self.values
        time = np.repeat(np.eye(24), 4, axis=0)
        panel = np.tile(np.eye(4)[:, 1:], (24, 1))
        z = np.column_stack([time, panel, level.ravel(), own.ravel(), x.ravel()])
        slope = np.linalg.lstsq(z, target.ravel(), rcond=None)[0][-1]
        self.assertAlmostEqual(slope, p.estimate(*self.values)[0], places=11)
        self.assertAlmostEqual(slope, .174490, places=6)

    def test_forecasts_do_not_see_targets(self):
        ref, _ = p.forecast(self.values)
        self.assertEqual((len(ref), ref[0][0], ref[-1][0]), (56, 2012, 2025))
        for date in (2012, 2018, 2025):
            other = self.flow.copy()
            other[date-1800:] = 0
            trials, _ = p.forecast(p.variables(other, self.dates, self.w))
            for a, b in zip(ref, trials):
                if a[0] <= date:
                    np.testing.assert_allclose(a[3:], b[3:])

    def test_both_reassignments(self):
        for order in product(permutations(range(3)), repeat=4):
            for arr in (self.w, self.w.swapaxes(1, 2)):
                alt = p.rewire(arr, order)
                np.testing.assert_allclose(arr.sum(axis=2), alt.sum(axis=2))
                self.assertFalse(np.diagonal(alt, axis1=1, axis2=2).any())

    def test_counts(self):
        counts = p.sign_counts(self.flow, self.w)
        self.assertTrue(all(sum(row[4:]) == row[3] for row in counts))
        for timing in ('supplier_first', 'same_year'):
            self.assertEqual(sum(row[3] for row in counts if row[0] == timing), 24*4*3)

    def test_incomplete_year_excluded(self):
        # Every numerical result should be identical with the provisional rows blanked out.
        self.s[-1] = np.nan
        with patch.object(p, 'read_stress', return_value=self.s):
            for name, generated in p.analysis().items():
                self.assertEqual(generated, (ROOT/'results'/name).read_text(encoding='utf-8'), name)

    def test_figure(self):
        with (ROOT/'results/rewiring.csv').open(encoding='utf-8', newline='') as f:
            self.assertEqual(figure.render(list(csv.DictReader(f))),
                             (ROOT/'results/rewiring.svg').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
