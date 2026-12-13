#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""技能效果文本解析测试。"""

from __future__ import annotations

import unittest
from fractions import Fraction

from seer.engine.effects import parse_effect


class TestParseEffect(unittest.TestCase):
    def test_damage_modifiers(self):
        self.assertEqual(parse_effect("忽略对手防御值和特防值的50%")["ignore_defense_pct"], 50)
        self.assertTrue(parse_effect("无视对手能力提升状态")["pierce_boost"])
        self.assertTrue(parse_effect("不会出现微弱")["no_weakness"])

    def test_self_stat(self):
        spec = parse_effect("技能使用成功时，100%改变自身攻击等级+2")
        self.assertEqual(spec["stat"], [{"target": "self", "stat": "atk", "delta": 2, "chance": 1.0}])

    def test_multi_stat(self):
        text = (
            "技能使用成功时，100%改变自身攻击等级+1；技能使用成功时，100%改变自身防御等级+1；"
            "技能使用成功时，100%改变自身速度等级+1"
        )
        spec = parse_effect(text)
        self.assertEqual([item["stat"] for item in spec["stat"]], ["atk", "def", "spe"])

    def test_probability(self):
        spec = parse_effect("技能使用成功时，15%改变对手特防等级-1")
        self.assertAlmostEqual(spec["stat"][0]["chance"], 0.15)
        self.assertEqual(spec["stat"][0]["delta"], -1)

    def test_status(self):
        spec = parse_effect("命中后100%令对方麻痹")
        self.assertEqual(spec["status"], {"name": "麻痹", "chance": 1.0})
        spec = parse_effect("命中后10%令对方冻伤")
        self.assertEqual(spec["status"], {"name": "冻伤", "chance": 0.1})

    def test_heal(self):
        self.assertEqual(parse_effect("恢复自身最大体力的1/2")["heal_fraction"], Fraction(1, 2))
        self.assertEqual(parse_effect("恢复自身100点体力")["heal_flat"], 100)

    def test_leech_move(self):
        spec = parse_effect("5回合吸取对方最大体力的1/8(对草系无效)")
        self.assertEqual(spec["status"], {"name": "寄生", "chance": 1.0})
        self.assertEqual(spec["status_duration"], 5)

    def test_regen_move(self):
        spec = parse_effect("3回合内每回合使用技能恢复自身最大体力的1/10")
        self.assertEqual(spec["regen"], {"turns": 3, "fraction": Fraction(1, 10)})

    def test_misc(self):
        self.assertTrue(parse_effect("消除对手能力提升状态")["clear_opponent_stages"])
        self.assertEqual(parse_effect("额外附加40点固定伤害")["fixed_damage"], 40)
        self.assertNotIn("fixed_damage_chance", parse_effect("额外附加40点固定伤害"))
        prob_fixed = parse_effect("10%概率额外附加100点固定伤害")
        self.assertEqual(prob_fixed["fixed_damage"], 100)
        self.assertAlmostEqual(prob_fixed["fixed_damage_chance"], 0.1)
        self.assertEqual(parse_effect("1回合做2~3次攻击")["multi_hit"], (2, 3))
        self.assertEqual(parse_effect("先出手的话威力为2倍")["power_if_first"], 2.0)
        self.assertEqual(parse_effect("抵挡下2次对手的攻击")["protect"], 2)


if __name__ == "__main__":
    unittest.main()


class TestDrainWording(unittest.TestCase):
    def test_drain_uses_sunshang_wording(self):
        spec = parse_effect("给予对方损伤的一半会回复自己的体力")
        self.assertEqual(str(spec.get("drain_fraction")), "1/2")
