"""Tests for the SimPy linear program solver

Run from the project directory with:  python -m unittest -v
"""

import unittest

import numpy as np

from simpy import simplex


class UserGuideExamples(unittest.TestCase):
    """The examples shown in the user guide (main.tex)"""

    def test_standard_form(self):
        value, x = simplex([[4, 6], [2, 6], [0, 1]], [120, 72, 10], [2, 4], form='standard')

        self.assertAlmostEqual(value, 64)
        np.testing.assert_allclose(x, [24, 4])

    def test_mixed_constraints(self):
        value, x = simplex([[6, 2], [5, 15], [1, 1]], [6, 15, 2], [0.3, 0.2],
                           form='geq', minimize=True, A_leq=[[0.6, 1]], b_leq=[3])

        self.assertAlmostEqual(value, 0.45)
        np.testing.assert_allclose(x, [0.5, 1.5])

    def test_unbounded(self):
        with self.assertRaisesRegex(ValueError, 'unbounded'):
            simplex([[1]], [5], [1], form='geq')

    def test_infeasible(self):
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            simplex([[1], [1]], [1, 2], [1])


class EqualityConstraintEdgeCases(unittest.TestCase):
    """Problems where finding the initial basis is difficult"""

    def assert_optimal(self, A, b, c, expected):
        """Solve a canonical form LP and check both the value and the solution

        Several of these problems have more than one optimal solution, so x is
        checked against the constraints instead of against a particular point.
        """
        value, x = simplex(A, b, c)

        self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(np.dot(c, x), expected)
        np.testing.assert_allclose(np.dot(A, x), b, atol=1e-8)
        self.assertTrue(np.all(x >= -1e-8), f'x has negative entries: {x}')

    def test_one_equation_one_variable(self):
        self.assert_optimal([[1]], [5], [1], expected=5)

    def test_square_system_needing_phase_one(self):
        self.assert_optimal([[2]], [4], [1], expected=2)

    def test_more_equations_than_variables(self):
        A = np.vstack((np.eye(4), np.eye(4)[:2]))  # last two rows are redundant
        self.assert_optimal(A, np.ones(6), np.ones(4), expected=4)

    def test_duplicate_constraint(self):
        self.assert_optimal([[1, 1, 0], [1, 1, 0]], [1, 1], [1, 0, 0], expected=1)

    def test_constraint_repeated_three_times(self):
        self.assert_optimal([[1, 1, 1, 1]] * 3, [2] * 3, [1, 0, 0, 0], expected=2)

    def test_degenerate_full_rank(self):
        self.assert_optimal([[1, 1, 0], [1, -1, 0]], [0, 0], [1, 1, 0], expected=0)

    def test_infeasible_with_more_equations_than_variables(self):
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            simplex([[1, 0], [0, 1], [1, 1]], [1, 1, 3], [1, 1])


if __name__ == '__main__':
    unittest.main()
