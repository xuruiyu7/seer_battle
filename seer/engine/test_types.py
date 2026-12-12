#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""属性克制表测试。

双属性按 4399 攻略站的“拆分求和再除”规则（默认），宝可梦式逐项相乘保留为对照模式。
"""

from __future__ import annotations

import unittest

from seer.engine.types import effectiveness, load_chart, single_multiplier, split_type_name


class TestTypeChart(unittest.TestCase):
    def test_chart_has_16_types(self):
        chart = load_chart()
        self.assertEqual(len(chart["types"]), 16)
        for required in ("水", "火", "草", "圣灵", "龙", "神秘"):
            self.assertIn(required, chart["types"])

    def test_water_vs_water_is_resisted(self):
        # 用户指出的关键点：水打水是 0.5，不是 1.0
        self.assertEqual(single_multiplier("水", "水"), 0.5)
        self.assertEqual(effectiveness("水", ["水"]), 0.5)

    def test_water_vs_fire_and_ground(self):
        self.assertEqual(effectiveness("水", ["火"]), 2.0)
        self.assertEqual(effectiveness("水", ["地面"]), 2.0)
        self.assertEqual(effectiveness("水", ["草"]), 0.5)

    def test_immunity(self):
        self.assertEqual(effectiveness("电", ["地面"]), 0.0)
        self.assertEqual(effectiveness("地面", ["飞行"]), 0.0)
        self.assertEqual(effectiveness("超能", ["光"]), 0.0)

    def test_single_vs_dual_seer_rule(self):
        # 两个 2 → 4
        self.assertEqual(effectiveness("草", ["水", "地面"]), 4.0)
        # 有 0 → 和/4：电打地面（0）+飞行（2）
        self.assertEqual(effectiveness("电", ["地面", "飞行"]), 0.5)
        # 其他 → 和/2：火打水（0.5）+草（2）
        self.assertEqual(effectiveness("火", ["水", "草"]), 1.25)
        # 双抗也只有 0.5，没有 0.25 这一档
        self.assertEqual(effectiveness("水", ["草", "圣灵"]), 0.5)

    def test_dual_vs_dual_is_average_of_two_coefficients(self):
        """战斗火（双属性技能）打 战斗/火（双属性精灵）：0.75，不是四个系数相乘的 0.25。"""
        self.assertEqual(effectiveness("战斗火", ["战斗", "火"]), 0.75)
        # 单属性技能打同一个双属性精灵：火 打 战斗/火 = (1.0 + 0.5)/2
        self.assertEqual(effectiveness("火", ["战斗", "火"]), 0.75)

    def test_dual_move_vs_single_defender(self):
        # 规则 3：地面(0) + 暗影(1) 打飞行 → (0+1)/4
        self.assertEqual(effectiveness("地面暗影", ["飞行"]), 0.25)
        # 两个都普通 → 和/2 = 1.0
        self.assertEqual(effectiveness("地面暗影", ["水"]), 1.0)

    def test_multiply_mode_is_kept_for_comparison(self):
        self.assertEqual(effectiveness("战斗火", ["战斗", "火"], mode="multiply"), 0.25)
        self.assertEqual(effectiveness("草", ["水", "地面"], mode="multiply"), 4.0)
        self.assertEqual(effectiveness("水", ["草", "圣灵"], mode="multiply"), 0.25)

    def test_compound_move_type(self):
        """复合技能属性（地面暗影）按分属性拆分后再合并。"""
        self.assertEqual(split_type_name("地面暗影"), ["地面", "暗影"])
        self.assertEqual(split_type_name("水"), ["水"])

    def test_unknown_type_raises(self):
        with self.assertRaises(KeyError):
            effectiveness("不存在", ["水"])
        with self.assertRaises(KeyError):
            effectiveness("水", ["不存在"])


if __name__ == "__main__":
    unittest.main()
