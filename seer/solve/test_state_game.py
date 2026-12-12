#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""state_game 的测试（小样本，快速）。"""

from __future__ import annotations

import unittest

from seer.engine import load_pet
from seer.sim.battle import Battle
from seer.sim.duel import greedy_action
from seer.solve.state_game import payoff_matrix, solve_state

P1 = load_pet("data/pets/359_布林克克.yaml")
P2 = load_pet("data/pets/306_鲁斯王_a.yaml")


def policy_b(battle, rng):
    return greedy_action(battle, "p2", rng)


class TestStateGame(unittest.TestCase):
    def test_payoff_matrix_shape(self):
        battle = Battle(P1, P2, seed=1, ignore_pp=True)
        matrix = payoff_matrix(
            battle,
            ["混沌潮汐", "闪光一击"],
            ["惊涛骇浪", "水流喷射"],
            lambda b: "混沌潮汐",
            policy_b,
            games=3,
        )
        self.assertEqual(len(matrix), 2)
        self.assertEqual(len(matrix[0]), 2)
        for row in matrix:
            for value in row:
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_solve_state(self):
        battle = Battle(P1, P2, seed=2, ignore_pp=True)
        result = solve_state(
            battle,
            ["混沌潮汐", "闪光一击"],
            ["惊涛骇浪", "水流喷射"],
            lambda b: "混沌潮汐",
            policy_b,
            games=3,
        )
        self.assertGreaterEqual(result["value"], 0.0)
        self.assertLessEqual(result["value"], 1.0)
        self.assertAlmostEqual(sum(result["row"]), 1.0, places=6)
        self.assertAlmostEqual(sum(result["col"]), 1.0, places=6)

    def test_state_is_preserved(self):
        battle = Battle(P1, P2, seed=3, ignore_pp=True)
        battle.p1.apply_damage(100)
        hp_before = battle.p1.hp
        payoff_matrix(
            battle,
            ["混沌潮汐"],
            ["惊涛骇浪"],
            lambda b: "混沌潮汐",
            policy_b,
            games=2,
        )
        self.assertEqual(battle.p1.hp, hp_before)  # 原 battle 不被修改

    def test_pp_is_part_of_state_and_isolated(self):
        """PP 也是状态：ignore_pp=False 时按 PP 结算，且不修改原 battle。"""
        battle = Battle(P1, P2, seed=4)
        battle.p1.moves[0]["pp"] = 1
        payoff_matrix(
            battle,
            ["混沌潮汐"],
            ["惊涛骇浪"],
            lambda b: b.legal_actions("p1")[0]["move"],
            policy_b,
            games=2,
        )
        self.assertEqual(battle.p1.moves[0]["pp"], 1)


if __name__ == "__main__":
    unittest.main()
