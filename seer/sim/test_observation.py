#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""观察层测试。"""

from __future__ import annotations

import unittest

from seer.engine.combatant import Combatant
from seer.engine.pet import load_pet
from seer.sim.battle import Battle
from seer.sim.observation import observation, revealed_species

PETS = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "pets"


class TestObservation(unittest.TestCase):
    def test_no_hidden_opponent_team(self):
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [
                Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
                Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            ],
            seed=1,
        )
        view = observation(battle, "p1")
        self.assertEqual(view["opponent"]["species"], "306")
        self.assertEqual(view["opponent_unseen"], 1)
        self.assertNotIn("hp", view["opponent"])  # 只给比例，不给精确血量
        self.assertEqual(len(view["me"]["bench"]), 0)

    def test_switch_reveals_species(self):
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [
                Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
                Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            ],
            seed=2,
        )
        battle.step("闪光一击", {"kind": "switch", "slot": 2})
        self.assertIn("303", revealed_species(battle, "p1"))
        self.assertEqual(observation(battle, "p1")["opponent_unseen"], 0)


if __name__ == "__main__":
    unittest.main()
