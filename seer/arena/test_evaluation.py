# -*- coding: utf-8 -*-
from __future__ import annotations

import random
import unittest
from pathlib import Path

import numpy as np

from seer.arena.evaluation import counter_multiplier, evaluate_v3, prune_dominated, race, threat, useless_actions
from seer.engine.pet import load_pet
from seer.sim.battle import Battle

META = Path(__file__).resolve().parents[2] / "data" / "meta" / "pets"


def pet(stem: str):
    return load_pet(META / f"{stem}.yaml")


@unittest.skipUnless(META.exists(), "需要常见配置库")
class EvaluationV3Test(unittest.TestCase):
    def test_boosts_change_the_race_and_threat(self):
        b = Battle.pvp([pet("947_超级果然多")], [pet("306_鲁斯王"), pet("274_塔克林"), pet("070_雷伊")], seed=0)
        guo, lu = b._side("p1"), b._side("p2")
        tak = b.teams["p2"][1]  # 龙系抗草：不强化时果然多打不过
        before = (race(guo, tak), threat(b, "p1"), evaluate_v3(b, "p2"))
        guo.stages.set("atk", 6)
        guo.stages.set("spe", 3)
        after = (race(guo, tak), threat(b, "p1"), evaluate_v3(b, "p2"))
        self.assertGreater(after[0], before[0])
        self.assertGreater(after[1], before[1])
        self.assertLess(after[2], before[2])  # 对方开满强化，AI 视角估值下降
        self.assertAlmostEqual(after[1], 1.0, delta=0.15)  # +6 的果然多能打赢全部

    def test_counter_move_counts_when_it_can_survive(self):
        lu = Battle.pvp([pet("306_鲁斯王")], [pet("804_迪符特")], seed=0)
        self.assertEqual(counter_multiplier(lu._side("p1")), 2.0)
        healthy = race(lu._side("p1"), lu._side("p2"))
        lu._side("p1").hp = 20  # 扛不住一下：反击无效
        weak = race(lu._side("p1"), lu._side("p2"))
        self.assertGreater(healthy, weak)

    def test_banked_crits_make_the_holder_stronger(self):
        b = Battle.pvp([pet("804_迪符特")], [pet("070_雷伊")], seed=0)
        plain = race(b._side("p1"), b._side("p2"), 0, 0)
        crit = race(b._side("p1"), b._side("p2"), 2, 0)
        self.assertGreaterEqual(crit, plain)

    def test_prune_dominated(self):
        values = np.array([[0.1, 0.2], [0.1, 0.5], [0.3, -0.1]])
        kept, actions, index = prune_dominated(values, ["a", "b", "c"])
        self.assertEqual(actions, ["b", "c"])


@unittest.skipUnless(META.exists(), "需要常见配置库")
class SearchT7Test(unittest.TestCase):
    def test_low_hp_lu_attacks_instead_of_counter_against_setup(self):
        """复盘第 7 回合：27 体力、更慢的鲁斯王面对正在强化的果然多，应当攻击而不是克制/剑舞。"""
        from seer.arena.bots import make_bot

        guo = pet("947_超级果然多")
        b = Battle.pvp([guo, pet("804_迪符特")], [pet("306_鲁斯王"), pet("274_塔克林"), pet("070_雷伊")], seed=0)
        b._side("p1").stages.set("atk", 2)
        b._side("p1").stages.set("spe", 1)
        b._side("p2").hp = 27
        decision = make_bot("search2t").policy(b, "p2", random.Random(7))
        probs = {a.get("move") or a.get("kind"): p for a, p in zip(decision["actions"], decision["strategy"])}
        self.assertLess(probs.get("克制", 0) + probs.get("剑舞", 0), 0.2, probs)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(META.exists(), "需要常见配置库")
class UselessActionsTest(unittest.TestCase):
    """必然没有收益的动作不该进候选：满血回复、对免疫属性用状态技。"""

    def battle(self, hp=None):
        b = Battle.pvp([pet("947_超级果然多")], [pet("303_丽莎布布")], seed=0)
        if hp is not None:
            b._side("p2").hp = hp
        return b

    def moves(self, b):
        return [a.get("move") for a in useless_actions(b, "p2", b.legal_actions("p2")) if a.get("kind") == "move"]

    def test_heal_at_full_hp_is_dropped(self):
        b = self.battle()                      # 丽莎布布满血
        self.assertNotIn("光合作用", self.moves(b))

    def test_heal_kept_when_hurt(self):
        b = self.battle(hp=100)
        self.assertIn("光合作用", self.moves(b))

    def test_leech_is_kept_even_against_grass(self):
        # 打草系本身无效，但对手换人时种子会种到新上场的精灵——收益取决于对手动作，
        # 不能提前剔除，交给矩阵博弈去算。
        b = self.battle(hp=100)
        self.assertIn("寄生种子", self.moves(b))
