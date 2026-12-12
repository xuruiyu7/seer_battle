#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""abstract_game 测试（极小样本）。"""

from __future__ import annotations

import unittest

from seer.engine.pet import load_pet
from seer.sim.battle import Battle
from seer.solve.abstract_game import AbstractConfig, evaluate, solve_abstract


class TestAbstractGame(unittest.TestCase):
    def test_state_value_and_strategy(self):
        a = load_pet("data/pets/359_布林克克.yaml")
        b = load_pet("data/pets/306_鲁斯王_a.yaml")
        config = AbstractConfig(buckets=3, rollouts=2, iterations=1, turn_cap=2)
        result = solve_abstract(a, b, ["混沌潮汐", "闪光一击"], ["惊涛骇浪", "水流喷射"], config, seed=1)
        self.assertEqual(len(result["strategies"]), 4)  # buckets-1 = 2 档 → 2×2 状态
        for state in result["strategies"].values():
            self.assertGreaterEqual(state["value"], 0.0)
            self.assertLessEqual(state["value"], 1.0)
            self.assertAlmostEqual(sum(state["row"]), 1.0, places=6)
            self.assertAlmostEqual(sum(state["col"]), 1.0, places=6)

    def test_per_stat_stage_tracking(self):
        a = load_pet("data/pets/359_布林克克.yaml")
        b = load_pet("data/pets/306_鲁斯王_a.yaml")
        config = AbstractConfig(
            buckets=3, rollouts=1, iterations=1, turn_cap=2,
            stage_stats=("spa",), stage_levels=2,
        )
        result = solve_abstract(a, b, ["混沌潮汐"], ["惊涛骇浪"], config, seed=2)
        self.assertEqual(len(result["strategies"]), 16)  # 2×2 HP × 2×2 spa 档


    def test_evaluate_uses_hp_difference(self):
        a = load_pet("data/pets/359_布林克克.yaml")
        b = load_pet("data/pets/306_鲁斯王_a.yaml")
        battle = Battle(a, b, seed=3)
        self.assertAlmostEqual(evaluate(battle), 0.5, places=6)
        battle.p2.apply_damage(100)
        self.assertGreater(evaluate(battle), 0.5)
        battle.p1.apply_damage(200)
        self.assertLess(evaluate(battle), 0.5)


    def test_history_length(self):
        a = load_pet("data/pets/359_布林克克.yaml")
        b = load_pet("data/pets/306_鲁斯王_a.yaml")
        config = AbstractConfig(buckets=2, rollouts=1, iterations=2, turn_cap=2, record_history=True)
        result = solve_abstract(a, b, ["混沌潮汐"], ["惊涛骇浪"], config, seed=4)
        self.assertEqual(len(result["history"]), 2)


if __name__ == "__main__":
    unittest.main()
