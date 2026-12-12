#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CFR 求解器测试。"""

from __future__ import annotations

import unittest

from seer.solve.cfr import best_response, solve_cfr
from seer.solve.matrix_game import solve


class TestCFR(unittest.TestCase):
    def test_matching_pennies(self):
        result = solve_cfr([[1, -1], [-1, 1]], iterations=3000)
        self.assertAlmostEqual(result.value, 0.0, delta=0.02)
        for prob in result.row + result.col:
            self.assertAlmostEqual(prob, 0.5, delta=0.02)

    def test_dominated_row(self):
        # 行 0 严格劣于行 1
        result = solve_cfr([[1, 1], [3, 2]], iterations=2000)
        self.assertGreater(result.row[1], 0.9)

    def test_matches_exact_solver_on_t1_matrix(self):
        # 丽莎 vs 迪符特 T1 矩阵（来自实测）
        matrix = [
            [0.01, 0.42, 0.71, 0.71],
            [0.76, 0.04, 0.34, 0.16],
            [0.51, 0.39, 0.63, 0.59],
            [0.00, 0.03, 0.31, 0.18],
            [0.00, 0.44, 0.59, 0.57],
        ]
        cfr = solve_cfr(matrix, iterations=5000)
        exact = solve(matrix)
        self.assertAlmostEqual(cfr.value, float(exact.value), delta=0.01)
        # 平衡策略应集中在护体/光合上
        self.assertGreater(cfr.row[2] + cfr.row[4], 0.9)


class TestBestResponse(unittest.TestCase):
    def test_matching_pennies_best_response(self):
        # 对手总出列 0：行 0 收益 1、行 1 收益 -1 → 最优行 0
        index, values = best_response([[1, -1], [-1, 1]], [1.0, 0.0])
        self.assertEqual(index, 0)
        self.assertEqual(values, [1.0, -1.0])

    def test_t1_best_response_to_pure_greedy(self):
        matrix = [
            [0.01, 0.42, 0.71, 0.71],
            [0.76, 0.04, 0.34, 0.16],
            [0.51, 0.39, 0.63, 0.59],
            [0.00, 0.03, 0.31, 0.18],
            [0.00, 0.44, 0.59, 0.57],
        ]
        # 贪心对手 = 只出“山神护体”（列 0）→ 最佳响应是叶绿光束（行 1，76%）
        index, values = best_response(matrix, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(index, 1)
        self.assertAlmostEqual(values[1], 0.76)


if __name__ == "__main__":
    unittest.main()
