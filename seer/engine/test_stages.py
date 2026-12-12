#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""能力等级测试（+6..-6）。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.engine.test_stages -v
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from seer.engine import Combatant, load_pet
from seer.engine.stages import StageSet, accuracy_multiplier
from damage_model import damage_for_roll


class TestStageSet(unittest.TestCase):
    def test_default_is_neutral(self):
        stages = StageSet()
        for stat in ("atk", "def", "spa", "spd", "spe"):
            self.assertEqual(stages.multiplier(stat), Fraction(1))

    def test_multiplier_table(self):
        stages = StageSet()
        stages.set("atk", 1)
        self.assertEqual(stages.multiplier("atk"), Fraction(3, 2))
        stages.set("atk", -1)
        self.assertEqual(stages.multiplier("atk"), Fraction(2, 3))
        stages.set("atk", 6)
        self.assertEqual(stages.multiplier("atk"), Fraction(4))
        stages.set("atk", -6)
        self.assertEqual(stages.multiplier("atk"), Fraction(1, 4))

    def test_bounds_and_hp(self):
        stages = StageSet()
        with self.assertRaises(ValueError):
            stages.set("atk", 7)
        with self.assertRaises(ValueError):
            stages.set("atk", -7)
        with self.assertRaises(ValueError):
            stages.set("hp", 1)

    def test_accuracy_penalty(self):
        """命中弱化是特例：前 3 级每级 -15%，之后每级 -10%。"""
        self.assertAlmostEqual(accuracy_multiplier(-1), 0.85)
        self.assertAlmostEqual(accuracy_multiplier(-2), 0.70)
        self.assertAlmostEqual(accuracy_multiplier(-3), 0.55)
        self.assertAlmostEqual(accuracy_multiplier(-4), 0.45)
        self.assertAlmostEqual(accuracy_multiplier(-6), 0.25)
        self.assertAlmostEqual(accuracy_multiplier(0), 1.0)

    def test_stage_multiplier_matches_sailor_rule(self):
        """其他能力：+n → 1+n/2；-n → 1/(1+n/2)。"""
        self.assertEqual(StageSet().multiplier("atk"), Fraction(1))
        stages = StageSet(); stages.set("atk", 3)
        self.assertEqual(stages.multiplier("atk"), Fraction(5, 2))
        stages.set("atk", -3)
        self.assertEqual(stages.multiplier("atk"), Fraction(2, 5))

    def test_reset(self):
        stages = StageSet()
        stages.set("spe", 3)
        stages.reset()
        self.assertEqual(stages.get("spe"), 0)


class TestStagedCombatant(unittest.TestCase):
    def test_staged_stats(self):
        pet = load_pet("data/pets/359_布林克克.yaml")
        combatant = Combatant.from_pet(pet)
        base_atk = combatant.stats["atk"]
        combatant.stages.set("atk", 2)
        self.assertEqual(combatant.staged("atk"), int(base_atk * 2))

    def test_stage_changes_damage(self):
        pet = load_pet("data/pets/359_布林克克.yaml")
        combatant = Combatant.from_pet(pet)
        defender = Combatant.from_pet(load_pet("data/pets/306_鲁斯王_a.yaml"))
        neutral = damage_for_roll(
            power=150, atk=combatant.staged("atk"), df=defender.staged("def"), roll=255
        )
        combatant.stages.set("atk", 2)
        boosted = damage_for_roll(
            power=150, atk=combatant.staged("atk"), df=defender.staged("def"), roll=255
        )
        self.assertGreater(boosted, neutral * 1.9)


if __name__ == "__main__":
    unittest.main()
