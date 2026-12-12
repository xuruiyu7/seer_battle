#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""observation 规则策略测试。"""

from __future__ import annotations

import unittest
from pathlib import Path

from seer.engine.combatant import Combatant
from seer.engine.pet import load_pet
from seer.sim.battle import Battle
from seer.sim.observation import observation
from seer.sim.policy import rule_policy

PETS = Path(__file__).resolve().parents[2] / "data" / "pets"


class TestRulePolicy(unittest.TestCase):
    def test_returns_legal_action(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=1,
        )
        action = rule_policy(battle, "p1")
        self.assertIn(action, battle.legal_actions("p1"))

    def test_picks_super_effective_move(self):
        # 草打水 2 倍：应选草系技能（金光绿叶 150 最高），而不是普通技能
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=2,
        )
        action = rule_policy(battle, "p1")
        self.assertEqual(action["kind"], "move")
        self.assertEqual(action["move"], "金光绿叶")

    def test_switches_to_type_counter_when_low(self):
        """残血且替补有属性优势时，应换人而不是硬拼。"""
        from seer.sim.teams import Team  # noqa: F401

        battle = Battle(
            [
                Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
                Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            ],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=4,
        )
        battle.p1.apply_damage(int(battle.p1.max_hp * 0.8))
        action = rule_policy(battle, "p1")
        self.assertEqual(action["kind"], "switch")
        self.assertEqual(action["slot"], 2)

    def test_observation_has_no_hidden_hp(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=3,
        )
        view = observation(battle, "p1")
        self.assertNotIn("hp", view["opponent"])
        self.assertIn("actions", view)


if __name__ == "__main__":
    unittest.main()
