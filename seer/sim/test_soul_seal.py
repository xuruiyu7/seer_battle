# -*- coding: utf-8 -*-
"""魂印“攻击固伤30”：攻击技能命中后额外 30 固定伤害；属性技不触发。"""

from __future__ import annotations

import dataclasses
import unittest

from seer.engine.combatant import Combatant
from seer.engine.paths import ROOT
from seer.engine.pet import load_pet
from seer.engine.soul_seals import soul_seal_passives
from seer.sim.battle import Battle

PETS = ROOT / "data" / "pets"


def _forced(kind, info):
    return {"roll": 230, "crit": False, "hit": True}.get(kind)


class SoulSealTest(unittest.TestCase):
    def setUp(self):
        self.gaia = load_pet(PETS / "261_盖亚.yaml")
        self.target = load_pet(PETS / "303_丽莎布布.yaml")

    def _damage(self, profile, move):
        battle = Battle(Combatant.from_pet(profile), Combatant.from_pet(self.target), seed=0)
        battle.oracle = _forced
        target_move = battle.p2.moves[1]["name"]
        events = battle.step(move, target_move)
        return next(e for e in events if e["type"] == "move" and e["user"] == "p1")

    def test_gaia_yaml_carries_the_seal(self):
        self.assertEqual(self.gaia.soul_seal, "攻击固伤30")
        kinds = [p["kind"] for p in Combatant.from_pet(self.gaia).passives]
        self.assertIn("attack_flat_damage", kinds)

    def test_attack_adds_exactly_30(self):
        without = dataclasses.replace(self.gaia, soul_seal="")
        with_seal = self._damage(self.gaia, "破元闪")
        base = self._damage(without, "破元闪")
        self.assertEqual(with_seal["damage"] - base["damage"], 30)
        self.assertEqual(with_seal["flat_damage"], 30)

    def test_zero_damage_or_protected_does_not_add_30(self):
        # 对方保护挡下时伤害为 0，魂印固伤不触发
        battle = Battle(Combatant.from_pet(self.gaia), Combatant.from_pet(self.target), seed=0)
        battle.oracle = _forced
        battle.p2.protect_turns = 1
        events = battle.step("破元闪", "花草能量")
        event = next(e for e in events if e["type"] == "move" and e["user"] == "p1")
        self.assertTrue(event.get("protected"))
        self.assertNotIn("flat_damage", event)

        # 属性完全免疫导致伤害 0 时也不加 30
        flying = load_pet(PETS / "321_哈尔翼蜂.yaml")
        g = Combatant.from_pet(self.gaia)
        g.moves = [{"name": "地震", "type": "地面", "category": "physical", "power": 100, "accuracy": 100, "pp": 5, "pp_max": 5, "priority": 5}]
        battle2 = Battle(g, Combatant.from_pet(flying), seed=0)
        battle2.oracle = _forced
        events2 = battle2.step("地震", battle2.p2.moves[0]["name"])
        event2 = next(e for e in events2 if e["type"] == "move" and e["user"] == "p1")
        self.assertEqual(event2["damage"], 0)
        self.assertNotIn("flat_damage", event2)

    def test_status_move_not_affected(self):
        event = self._damage(self.gaia, "返璞归真")
        self.assertNotIn("flat_damage", event)

    def test_unknown_seal_rejected(self):
        with self.assertRaises(ValueError):
            soul_seal_passives("不存在的魂印")


if __name__ == "__main__":
    unittest.main()
