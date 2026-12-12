# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from seer.engine.pet import load_pet
from seer.solve.move_effects import dodge, fixed_damage, flat_regen, power_multiplier_chance

ROOT = Path(__file__).resolve().parents[2]


class TestMoveEffects(unittest.TestCase):
    def test_puni_life(self):
        pet = load_pet(ROOT / "data" / "pets" / "300_谱尼.yaml")
        move = next(m for m in pet.moves if m["name"] == "生命")
        self.assertEqual(flat_regen(move), (100, 5))

    def test_puni_void(self):
        pet = load_pet(ROOT / "data" / "pets" / "300_谱尼.yaml")
        move = next(m for m in pet.moves if m["name"] == "虚无")
        self.assertEqual(dodge(move), 2)

    def test_fixed_damage(self):
        self.assertEqual(fixed_damage({"effect": "附加40点固定伤害"}), 40)

    def test_power_multiplier(self):
        pet = load_pet(ROOT / "data" / "pets" / "070_雷伊.yaml")
        move = next(m for m in pet.moves if m["name"] == "雷神天明闪")
        self.assertEqual(power_multiplier_chance(move), (0.1, 4))


if __name__ == "__main__":
    unittest.main()
