# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import time
import unittest

from seer.solve.fast_matrix import solve_fast
from seer.solve.matrix_game import solve


class FastMatrixTest(unittest.TestCase):
    def test_matches_exact_solver_on_random_games(self):
        rng = random.Random(0)
        for size in (2, 3, 4):
            for _ in range(15):
                matrix = [[rng.uniform(-1, 1) for _ in range(size)] for _ in range(size)]
                exact = solve(matrix)
                fast = solve_fast(matrix, iterations=2000)
                self.assertAlmostEqual(fast.value, float(exact.value), delta=0.01)
                self.assertLess(fast.exploitability, 0.02)

    def test_rock_paper_scissors(self):
        fast = solve_fast([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], iterations=3000)
        self.assertAlmostEqual(fast.value, 0.0, delta=0.01)
        for p in fast.row:
            self.assertAlmostEqual(p, 1 / 3, delta=0.02)

    def test_pure_saddle_is_exact(self):
        fast = solve_fast([[3, 5], [1, 4]])
        self.assertEqual(fast.value, 3.0)
        self.assertEqual(list(fast.row), [1.0, 0.0])
        self.assertEqual(list(fast.col), [1.0, 0.0])

    def test_speed_9x9(self):
        rng = random.Random(1)
        matrix = [[rng.uniform(-1, 1) for _ in range(9)] for _ in range(9)]
        start = time.perf_counter()
        for _ in range(20):
            result = solve_fast(matrix)
        per_call = (time.perf_counter() - start) / 20
        self.assertLess(per_call, 0.05)
        self.assertLess(result.exploitability, 0.05)


if __name__ == "__main__":
    unittest.main()
