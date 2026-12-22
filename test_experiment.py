"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_unused_feature_gets_nothing(self):
        rows = np.array([[1.0, 5.0]])
        out = shapley_rows(lambda X: X[:, 0], rows, np.zeros((3, 2)), n_orders=4)
        np.testing.assert_allclose(out, [[1.0, 0.0]])

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
