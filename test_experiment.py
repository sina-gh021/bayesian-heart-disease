import unittest

import numpy as np
import pandas as pd
from pgmpy.estimators import BDeu, BIC

from experiment import DiscreteScore, count_table


class TestExperiment(unittest.TestCase):
    def setUp(self):
        self.values = np.array([[a, b, c] for a in range(2) for b in range(3) for c in range(2)])
        self.values = np.repeat(self.values, np.arange(1, 13), axis=0)
        self.sizes = np.array([2, 3, 2])
        self.frame = pd.DataFrame(self.values, columns=["a", "b", "c"])

    def test_scores_match_pgmpy(self):
        for name, pgmpy_score in [("BIC", BIC(self.frame)),
                                  ("BDeu", BDeu(self.frame, equivalent_sample_size=5))]:
            actual = DiscreteScore(self.frame, self.sizes, name, 5)
            for parents in [[], ["a"], ["a", "b"], ["b", "a"]]:
                self.assertAlmostEqual(actual.local_score("c", parents),
                                       pgmpy_score.local_score("c", parents))

    def test_counts_keep_unobserved_state(self):
        counts = count_table(self.values[self.values[:, 1] != 2], self.sizes, 0, (1,))
        self.assertEqual(counts.shape, (3, 2))
        np.testing.assert_array_equal([0, 0], counts[2])


if __name__ == "__main__":
    unittest.main()
