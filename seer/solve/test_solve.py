#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seer.solve 的黄金测试。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.solve.test_solve -v
"""

from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path

from seer.engine import load_pet
from seer.solve.matrix_game import solve, solve_2x2
from seer.solve.one_v_one import CombatSpec, MoveDist, build_matchup, solve_matchup

ROOT = Path(__file__).resolve().parents[2]
PETS = ROOT / "data" / "pets"


class TestMatrixGame(unittest.TestCase):
    def test_saddle_point(self):
        # (1,2) 既是第 1 行的最小、也是第 2 列的最大
        sol = solve([[2, 1], [3, 0]])
        self.assertEqual(sol.value, Fraction(1))
        self.assertEqual(sol.row, (Fraction(1), Fraction(0)))
        self.assertEqual(sol.col, (Fraction(0), Fraction(1)))

    def test_matching_pennies(self):
        sol = solve_2x2(1, -1, -1, 1)
        self.assertEqual(sol.value, Fraction(0))
        self.assertEqual(sol.row, (Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(sol.col, (Fraction(1, 2), Fraction(1, 2)))

    def test_three_by_three_rps(self):
        # 石头剪刀布，对称 → 值 0，均匀混合
        matrix = [
            [0, -1, 1],
            [1, 0, -1],
            [-1, 1, 0],
        ]
        sol = solve(matrix)
        self.assertEqual(sol.value, Fraction(0))
        self.assertEqual(sol.row, (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)))

    def test_row_strategy_is_valid(self):
        sol = solve([[1, 2], [3, 1]])
        self.assertAlmostEqual(float(sum(sol.row)), 1.0)
        self.assertAlmostEqual(float(sum(sol.col)), 1.0)
        self.assertTrue(all(x >= 0 for x in sol.row))
        self.assertTrue(all(y >= 0 for y in sol.col))


def det(name: str, damage: int) -> MoveDist:
    return MoveDist(name=name, dist=((damage, 1.0),))


class TestOneVOneToy(unittest.TestCase):
    def test_first_player_race(self):
        """P2 先手；P1 两下打死对方，P2 要六下 → P1 必胜。"""
        p1 = CombatSpec("A", hp=6, speed=10, moves=(det("a", 3), det("a2", 3)))
        p2 = CombatSpec("B", hp=6, speed=20, moves=(det("b", 1), det("b2", 1)))
        result = solve_matchup(p1, p2)
        self.assertAlmostEqual(result.value, 1.0)
        self.assertEqual(result.states, 36)

    def test_second_player_race(self):
        """反过来：P2 两下打死 P1 → P1 胜率 0。"""
        p1 = CombatSpec("A", hp=6, speed=10, moves=(det("a", 1), det("a2", 1)))
        p2 = CombatSpec("B", hp=6, speed=20, moves=(det("b", 3), det("b2", 3)))
        result = solve_matchup(p1, p2)
        self.assertAlmostEqual(result.value, 0.0)

    def test_strategies_are_probabilities(self):
        p1 = CombatSpec("A", hp=8, speed=10, moves=(det("a", 2), det("a2", 4)))
        p2 = CombatSpec("B", hp=8, speed=20, moves=(det("b", 3), det("b2", 1)))
        result = solve_matchup(p1, p2)
        self.assertGreaterEqual(result.value, 0.0)
        self.assertLessEqual(result.value, 1.0)
        self.assertAlmostEqual(sum(result.row_strategy), 1.0)
        self.assertAlmostEqual(sum(result.col_strategy), 1.0)

    def test_same_speed_mirror_is_half(self):
        """同速镜像对局：双方完全相同，胜率应恰好 0.5。"""
        pet = load_pet(PETS / "359_布林克克.yaml")
        s1, s2 = build_matchup(pet, pet)
        s1 = CombatSpec(s1.name, 60, s1.speed, s1.moves)
        s2 = CombatSpec(s2.name, 60, s2.speed, s2.moves)
        self.assertEqual(s1.speed, s2.speed)
        result = solve_matchup(s1, s2)
        self.assertAlmostEqual(result.value, 0.5, places=6)
        self.assertEqual(result.states, 60 * 60)


class TestRealMatchup(unittest.TestCase):
    def test_build_359_vs_306(self):
        pet1 = load_pet(PETS / "359_布林克克.yaml")
        pet2 = load_pet(PETS / "306_鲁斯王_a.yaml")
        spec1, spec2 = build_matchup(pet1, pet2)
        self.assertEqual(spec1.hp, 424)
        self.assertEqual(spec2.hp, 420)
        self.assertEqual(spec1.speed, 217)
        self.assertEqual(spec2.speed, 241)
        self.assertEqual(len(spec1.moves), 2)
        # 伤害分布概率和应为 1
        for move in (*spec1.moves, *spec2.moves):
            self.assertAlmostEqual(sum(p for _, p in move.dist), 1.0, places=9)

    def test_small_hp_solves(self):
        pet1 = load_pet(PETS / "359_布林克克.yaml")
        pet2 = load_pet(PETS / "306_鲁斯王_a.yaml")
        spec1, spec2 = build_matchup(pet1, pet2)
        spec1 = CombatSpec(spec1.name, 40, spec1.speed, spec1.moves)
        spec2 = CombatSpec(spec2.name, 40, spec2.speed, spec2.moves)
        result = solve_matchup(spec1, spec2)
        self.assertEqual(result.states, 40 * 40)
        self.assertGreaterEqual(result.value, 0.0)
        self.assertLessEqual(result.value, 1.0)

    def test_water_mirror_default_one_is_three_hit_race(self):
        """默认 ×1：水打水 ×0.5，双方都要 3-4 发，359 靠更高伤害拿到约 80% 胜率。"""
        pet1 = load_pet(PETS / "359_布林克克.yaml")
        pet2 = load_pet(PETS / "306_鲁斯王_a.yaml")
        s1, s2 = build_matchup(pet1, pet2)
        self.assertGreater(s2.speed, s1.speed)  # 鲁斯王先手
        result = solve_matchup(s1, s2)
        self.assertGreater(result.value, 0.5)
        self.assertLess(result.value, 1.0)

    def test_global_multiplier_changes_value(self):
        """×1 与 ×2 的胜率不同（数据修正后不再断言具体数值，避免随数据漂移）。"""
        pet1 = load_pet(PETS / "359_布林克克.yaml")
        pet2 = load_pet(PETS / "306_鲁斯王_a.yaml")
        s1, s2 = build_matchup(pet1, pet2)
        v1 = solve_matchup(s1, s2).value
        s1b, s2b = build_matchup(pet1, pet2, global_multiplier=2)
        v2 = solve_matchup(s1b, s2b).value
        for value in (v1, v2):
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertNotAlmostEqual(v1, v2, places=3)

    def test_global_multiplier_scales_damage(self):
        """×2 的伤害应约为 ×1 的两倍（floor 取整会有小误差）。"""
        pet1 = load_pet(PETS / "359_布林克克.yaml")
        pet2 = load_pet(PETS / "306_鲁斯王_a.yaml")
        double, _ = build_matchup(pet1, pet2, global_multiplier=2)
        single, _ = build_matchup(pet1, pet2, global_multiplier=1)
        self.assertAlmostEqual(
            double.moves[0].max_damage, 2 * single.moves[0].max_damage, delta=3
        )


if __name__ == "__main__":
    unittest.main()
