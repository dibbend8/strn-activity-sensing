"""Regression checks for numerical comparison, independent of simulation reruns."""
import unittest
from check_reproduction import compare


class ComparisonTests(unittest.TestCase):
    def test_roundoff_is_accepted_but_material_change_is_not(self):
        self.assertFalse(compare({'mean': 81.44}, {'mean': 81.44 + 1e-12}))
        self.assertTrue(compare({'mean': 81.44}, {'mean': 81.441}))

    def test_discrete_plan_and_structure_are_strict(self):
        self.assertTrue(compare({'K': [27], 'sense': True}, {'K': [28], 'sense': True}))
        self.assertTrue(compare({'K': [27]}, {'K': [27.000000000001]}))
        self.assertTrue(compare({'sense': True}, {'sense': 1}))
        self.assertTrue(compare({'mean': 1.0}, {}))

    def test_nan_never_passes(self):
        self.assertTrue(compare(float('nan'), float('nan')))

    def test_task_completion_order_does_not_matter(self):
        rows = [dict(kind='refined', J=27, Lam=108, gain=1.2),
                dict(kind='refined', J=54, Lam=108, gain=3.4)]
        self.assertFalse(compare(rows, rows[::-1]))


if __name__ == '__main__':
    unittest.main()
