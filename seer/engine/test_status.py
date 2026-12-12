#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""异常状态规则测试（按玩家提供的游戏内状态表）。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.engine.test_status -v
"""

from __future__ import annotations

import unittest

from seer.engine.status import (
    ALIASES,
    STATUS_NAMES,
    attack_power_multiplier,
    default_turns,
    heals_opponent,
    is_control,
    load_rules,
    max_turns,
    normalize_status,
    reapply_doubles,
    tick_damage,
    wakes_on_hit,
)


class TestStatusRules(unittest.TestCase):
    def test_rules_cover_all_status_names(self):
        rules = load_rules()
        for name in STATUS_NAMES:
            self.assertIn(name, rules["status"])

    def test_chinese_aliases(self):
        self.assertEqual(normalize_status("麻痹"), "paralysis")
        self.assertEqual(normalize_status("中毒"), "poison")
        self.assertEqual(normalize_status("寄生"), "leech")
        self.assertEqual(set(ALIASES.values()) - set(STATUS_NAMES), set())

    def test_poison_and_burn_tick_eighth(self):
        self.assertEqual(tick_damage("poison", 424), 53)
        self.assertEqual(tick_damage("burn", 400), 50)
        self.assertEqual(tick_damage("frostbite", 400), 50)
        self.assertEqual(tick_damage("none", 424), 0)

    def test_poison_reapply_does_not_double_and_debuffs_have_turn_range(self):
        from seer.engine.status import has_turn_range, min_turns

        self.assertFalse(reapply_doubles("poison"))
        self.assertFalse(reapply_doubles("burn"))
        for st in ("poison", "burn", "frostbite"):
            self.assertTrue(has_turn_range(st), st)
            self.assertEqual((min_turns(st), max_turns(st)), (1, 3))

    def test_burn_halves_attack_power(self):
        self.assertEqual(attack_power_multiplier("burn"), 0.5)
        self.assertEqual(attack_power_multiplier("none"), 1.0)

    def test_control_statuses_skip_turns(self):
        for status in ("paralysis", "afraid", "fatigue", "sleep", "petrify"):
            self.assertTrue(is_control(status), status)
            self.assertGreater(default_turns(status), 0, status)
        # 麻痹是控制类，不是速度减半
        self.assertTrue(is_control("paralysis"))

    def test_sleep_wakes_on_hit(self):
        self.assertTrue(wakes_on_hit("sleep"))
        self.assertFalse(wakes_on_hit("paralysis"))

    def test_leech_heals_opponent(self):
        self.assertTrue(heals_opponent("leech"))
        self.assertFalse(heals_opponent("poison"))

    def test_unknown_status_raises(self):
        with self.assertRaises(KeyError):
            normalize_status("不存在的状态")


if __name__ == "__main__":
    unittest.main()
