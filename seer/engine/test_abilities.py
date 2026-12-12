# -*- coding: utf-8 -*-
import unittest
from pathlib import Path

from seer.engine.abilities import ability_passives
from seer.engine.combatant import Combatant
from seer.engine.pet import load_pet

ROOT = Path(__file__).resolve().parents[2]


class TestAbilities(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(ability_passives("未开启"), ())
        kinds = {p["kind"] for p in ability_passives("流水")}
        self.assertIn("type_damage_multiplier", kinds)
        self.assertEqual(ability_passives("坚硬")[0]["value"], 0.05)
        self.assertEqual(ability_passives("瞬杀")[0]["value"], 0.03)
        self.assertEqual(ability_passives("回神")[0]["value"], 0.03)
        self.assertEqual(ability_passives("顽强")[0]["value"], 0.03)
        self.assertEqual(ability_passives("会心")[0]["value"], 0.05)

    def test_combatant_attaches(self):
        pet = load_pet(ROOT / "data" / "pets" / "300_谱尼.yaml")
        combatant = Combatant.from_pet(pet)
        kinds = {p["kind"] for p in combatant.passives}
        self.assertIn("crit_bonus", kinds)

    def test_type_ability(self):
        pet = load_pet(ROOT / "data" / "pets" / "729_鱼龙王.yaml")
        combatant = Combatant.from_pet(pet)
        boost = [p for p in combatant.passives if p.get("kind") == "type_damage_multiplier"]
        self.assertTrue(boost)
        self.assertEqual(boost[0]["type"], "冰")


if __name__ == "__main__":
    unittest.main()
