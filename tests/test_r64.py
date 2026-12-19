"""CPU checks for published heads, thresholds and routing."""

import unittest
import numpy as np
from r64.metrics import error, summarize
from r64.model import configuration
from r64.ranking import decisions, scores
from r64.coverage import check
from r64.motion import deviation, prior, eligible


class Baseline(unittest.TestCase):
    def test_error_and_direction(self):
        a = np.eye(4)
        a[:2, :2] = [[0, -1], [1, 0]]
        a[0, 3] = 2.5
        np.testing.assert_allclose(error(a, np.eye(4)), [90.0, 2.5])
        np.testing.assert_allclose(error(a, a), [0, 0])
        a[2, 2] = -1
        with self.assertRaises(ValueError):
            error(a, np.eye(4))

    def test_success_subset(self):
        x = [[5, 0], [0, 2], [1, 1], [1, 0.5]]
        for limits, n in [([5, 2], 2), ([5, 1], 1), ([2, 0.5], 0)]:
            out = summarize(x, limits)
            self.assertEqual(out["success"], n)
            self.assertEqual(out["all_rte_m"], 0.875)
            self.assertEqual(out["success_rre_deg"], 1 if n else None)

    def test_motion_and_gate(self):
        _, (model, ranker, rule, checked) = configuration()
        self.assertTrue(checked)
        self.assertIsNone(configuration(motion=False)[1])
        self.assertFalse(eligible(np.zeros((512, 3)), np.zeros((4096, 3))))
        p = np.eye(4)
        p[:3, 3] = prior(0, model)
        self.assertAlmostEqual(deviation(p, model), 0)
        x = np.zeros((2, 8, 70))
        q = scores(x, ranker)
        self.assertEqual(q.shape, (2, 7))
        q[:] = 0
        q[:, 2] = 1
        picks = decisions(q, np.array([2.2, 2.21]), rule)
        np.testing.assert_array_equal(picks, [0, 3])
        np.testing.assert_array_equal(check(x, picks)[0], [0, 0])
        x[1, 3, 10] = 1
        np.testing.assert_array_equal(check(x, picks)[0], [0, 3])


if __name__ == "__main__":
    unittest.main()
