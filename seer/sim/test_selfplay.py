#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""6v6 自对弈测试。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.sim.test_selfplay -v
"""

from __future__ import annotations

import unittest

from seer.engine import load_pets
from seer.sim.battle import Battle
from seer.sim.selfplay import greedy_action, play, random_action, switch_score, win_rate

PETS = load_pets("data/pets")


def team(ids):
    return [PETS[key] for key in ids]


TEAM_A = team(["300_谱尼", "306_鲁斯王_a", "359_布林克克", "303_丽莎布布", "587_墨杜萨", "907_巴贝特"])
TEAM_B = team(["570_克拉肯", "760_炎魔", "811_始祖灵兽", "947_超级果然多", "798_卡修斯", "125_萨格罗斯"])


class TestSelfplay(unittest.TestCase):
    def test_six_vs_six_finishes(self):
        battle = Battle(TEAM_A, TEAM_B, seed=1, battle_id="t1")
        result = play(battle, seed=1)
        self.assertTrue(battle.finished)
        self.assertIn(result["result"]["winner"], ("p1", "p2", "draw"))
        self.assertGreater(result["turns"], 0)
        self.assertEqual(len(result["log"]["teams"]["p1"]), 6)

    def test_same_seed_reproducible(self):
        first = play(Battle(TEAM_A, TEAM_B, seed=7), seed=7)
        second = play(Battle(TEAM_A, TEAM_B, seed=7), seed=7)
        self.assertEqual(first["result"]["winner"], second["result"]["winner"])
        self.assertEqual(first["turns"], second["turns"])

    def test_win_rate_sums_to_games(self):
        stats = win_rate(5, TEAM_A, TEAM_B, seed=3)
        self.assertEqual(stats["games"], 5)
        self.assertEqual(stats["p1"] + stats["p2"] + stats["draw"], 5)

    def test_legal_actions_exclude_fainted_and_empty_pp(self):
        battle = Battle(TEAM_A, TEAM_B, seed=2)
        battle.teams["p1"][1].apply_damage(10_000)
        battle.p1.moves[0]["pp"] = 0
        actions = battle.legal_actions("p1")
        switches = [a["slot"] for a in actions if a["kind"] == "switch"]
        moves = [a["move"] for a in actions if a["kind"] == "move"]
        self.assertNotIn(2, switches)
        self.assertNotIn(battle.p1.moves[0]["name"], moves)
        self.assertIn(3, switches)

    def test_switch_score_prefers_type_advantage(self):
        """对面是水系时，草系替补（2 倍克制）的换人分应高于超能系。"""
        battle = Battle(
            [PETS["300_谱尼"], PETS["303_丽莎布布"], PETS["587_墨杜萨"]],
            [PETS["306_鲁斯王_a"]],
            seed=15,
        )
        self.assertGreater(switch_score(battle, "p1", 1), switch_score(battle, "p1", 2))

    def test_switch_score_turn_cost(self):
        battle = Battle(
            [PETS["300_谱尼"], PETS["303_丽莎布布"]],
            [PETS["306_鲁斯王_a"]],
            seed=16,
        )
        base = switch_score(battle, "p1", 1)
        self.assertAlmostEqual(switch_score(battle, "p1", 1, turn_cost=1.0), base - 1.0)

    def test_greedy_policy_is_legal(self):
        import random

        battle = Battle(TEAM_A, TEAM_B, seed=13)
        rng = random.Random(13)
        action = greedy_action(battle, "p1", rng)
        self.assertIn(action, battle.legal_actions("p1"))

    def test_win_rate_with_two_policies(self):
        stats = win_rate(
            2, TEAM_A, TEAM_B, seed=15, policy=greedy_action, p2_policy=random_action
        )
        self.assertEqual(stats["p1"] + stats["p2"] + stats["draw"], 2)

    def test_greedy_win_rate(self):
        stats = win_rate(3, TEAM_A, TEAM_B, seed=14, policy=greedy_action)
        self.assertEqual(stats["p1"] + stats["p2"] + stats["draw"], 3)

    def test_random_action_is_legal(self):
        import random

        battle = Battle(TEAM_A, TEAM_B, seed=9)
        rng = random.Random(9)
        for _ in range(20):
            if battle.finished:
                break
            a1 = random_action(battle, "p1", rng)
            a2 = random_action(battle, "p2", rng)
            battle.step(a1, a2)


if __name__ == "__main__":
    unittest.main()
