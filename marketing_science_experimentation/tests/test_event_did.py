import unittest
import numpy as np
from src.event_did import cohorts, event_did


class Intertemporal(unittest.TestCase):
    def setUp(self):
        # Duas regiões ligam, desligam e voltam. A terceira liga depois.
        self.z = np.array(
            [
                [0, 0, 1, 0, 1],
                [0, 0, 1, 0, 1],
                [0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        self.y = np.arange(5)[None, :] + 10 * np.arange(5)[:, None]
        self.y[:2, 2:] += np.array([[4, 2, 6], [-2, -1, -3]])
        self.y[2, 3:] += [8, 3]

    def test_heterogeneity_and_reversal(self):
        self.assertAlmostEqual(event_did(self.y, self.z, 0)["effect"], (4 - 2 + 8) / 3)
        self.assertAlmostEqual(event_did(self.y, self.z, 1)["effect"], (2 - 1 + 3) / 3)
        self.assertAlmostEqual(event_did(self.y, self.z, 2)["effect"], 1.5)
        self.assertAlmostEqual(event_did(self.y, self.z, 0, placebo=True)["effect"], 0)

    def test_off_is_not_never_treated(self):
        groups = list(cohorts(self.z, 1))
        self.assertEqual(len(groups), 2)
        for _, _, ctrl in groups:
            np.testing.assert_array_equal(ctrl, [3, 4])
        self.assertEqual(
            event_did(self.y[:3], self.z[:3], 0)["status"], "insufficient_support"
        )

    def test_jackknife(self):
        z = np.vstack([self.z, self.z[-1]])
        y = np.vstack([self.y, [0, 1, 5, 2, 8]])
        estimate = event_did(y, z, 0)
        others = [
            event_did(np.delete(y, i, 0), np.delete(z, i, 0), 0)["effect"]
            for i in range(6)
        ]
        self.assertAlmostEqual(estimate["se"], np.std(others) * np.sqrt(5))

    def test_input(self):
        with self.assertRaises(ValueError):
            event_did(self.y, 1 - self.z, 0)
        with self.assertRaises(ValueError):
            event_did(self.y[:, :3], self.z, 0)
