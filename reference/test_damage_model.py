#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""damage_model.py 的黄金测试。

这些测试锁定的是"我们当前认为正确的公式"，不是"游戏事实上正确的公式"。
P0 阶段每校准出一条新机制，就往这里加一条测试；CI 必须全绿。
"""

from fractions import Fraction
import unittest

from damage_model import (
    CRIT_RATE_DEFAULT,
    ROLLS,
    calc_stat,
    combat_stats,
    convolve,
    damage_base,
    damage_base_fraction,
    damage_distribution,
    damage_for_roll,
    effective_speed,
    expected_damage,
    prob_at_least,
    quantile,
    speed_order_probability,
    stage_multiplier,
    summarize,
)


class TestStats(unittest.TestCase):
    def test_hp_formula(self):
        # 100 级：2*100 + 31 + 252//4 + 110 = 404
        self.assertEqual(calc_stat(100, 31, 252, is_hp=True), 404)

    def test_physical_formula(self):
        # 2*100 + 31 + 63 + 5 = 299
        self.assertEqual(calc_stat(100, 31, 252), 299)

    def test_nature_floor(self):
        # 299 * 1.1 = 328.9 -> 328
        self.assertEqual(calc_stat(100, 31, 252, nature=1.1), 328)
        # 299 * 0.9 = 269.1 -> 269
        self.assertEqual(calc_stat(100, 31, 252, nature=0.9), 269)

    def test_zero_ev(self):
        self.assertEqual(calc_stat(100, 31, 0), 236)

    def test_invalid_iv(self):
        with self.assertRaises(ValueError):
            calc_stat(100, 32, 0)

    def test_ev_fraction_254(self):
        """学习力保留 1/4 分数：254 的项比 252 多 1 点（P0 实测）。"""
        # 306 鲁斯王 a：base 95 + 性格 1.1 -> 318；若用 ev//4 只会得 317
        self.assertEqual(calc_stat(95, 31, 254, nature=1.1), 318)
        self.assertEqual(calc_stat(95, 31, 252, nature=1.1), 317)

    def test_ev_fraction_255(self):
        """255 学习力 = 63.75 点；先 //4 会少 1 点。"""
        # 306 鲁斯王 b：base 93、个体 28、防御 255、性格 1.1 -> 311
        self.assertEqual(calc_stat(93, 28, 255, nature=1.1), 311)
        self.assertEqual(calc_stat(93, 28, 252, nature=1.1), 310)

    def test_ev_fraction_attack(self):
        """359 布林克克：base 118、攻击 254、固执 -> 369（旧写法给 368）。"""
        self.assertEqual(calc_stat(118, 31, 254, nature=1.1), 369)

    def test_hp_exact_ev(self):
        """体力同样保留分数：2*124+28+63.75 -> floor 339，+110 = 449。"""
        self.assertEqual(calc_stat(124, 28, 255, is_hp=True), 449)

    def test_level_99_sample(self):
        """318 卡鲁克斯是 99 级样本，验证等级项。"""
        self.assertEqual(calc_stat(117, 31, 255, level=99), 330)
        self.assertEqual(calc_stat(95, 31, 254, nature=1.1, level=99), 315)

    def test_combat_stats(self):
        stats = combat_stats(
            {"hp": 100, "atk": 100, "def": 90, "spa": 80, "spd": 85, "spe": 110},
            evs={"hp": 252, "atk": 252, "spe": 4},
            nature={"atk": 1.1, "spa": 0.9},
        )
        self.assertEqual(stats["hp"], 404)
        self.assertEqual(stats["atk"], 328)
        # 特攻：2*80+31+0+5 = 196; 196*0.9 = 176.4 -> 176
        self.assertEqual(stats["spa"], 176)


class TestSpeed(unittest.TestCase):
    def test_stage_table(self):
        self.assertEqual(stage_multiplier(0), Fraction(1))
        self.assertEqual(stage_multiplier(2), Fraction(2))
        self.assertEqual(stage_multiplier(-2), Fraction(1, 2))

    def test_effective_speed(self):
        # 300 * 1.5 = 450
        self.assertEqual(effective_speed(300, 1), 450)

    def test_speed_tie(self):
        self.assertEqual(speed_order_probability(300, 300), Fraction(1, 2))
        self.assertEqual(speed_order_probability(301, 300), Fraction(1))
        self.assertEqual(
            speed_order_probability(300, 300, priority_a=1, priority_b=0), Fraction(1)
        )


class TestDamage(unittest.TestCase):
    def test_base(self):
        # (42*80*300//200)//50 + 2 = 5040//50 + 2 = 102
        self.assertEqual(damage_base(100, 80, 300, 200), 102)

    def test_base_fraction_keeps_decimals(self):
        """公式主体保留小数：42×80×300/(200×50)+2 = 102.8。"""
        self.assertEqual(damage_base_fraction(100, 80, 300, 200), Fraction(514, 5))
        self.assertEqual(damage_base(100, 80, 300, 200), 102)

    def test_fractional_base_changes_damage(self):
        """211.432×1.5 = 317.1 → 317；先取整会得 316。"""
        value = damage_for_roll(
            power=150, atk=369, df=222, roll=255, type_mult=1, stab=1.5
        )
        self.assertEqual(value, 317)

    def test_plain_level_term(self):
        # 手游写法：(Lv*0.4) 且末尾不加 2 -> (40*80*300//200)//50 = 96
        self.assertEqual(
            damage_base(100, 80, 300, 200, level_term="plain", base_add=0), 96
        )

    def test_rounding_variants(self):
        floor_dist = damage_distribution(
            power=80, atk=300, df=200, type_mult=2, stab=1.5, rounding="floor"
        )
        round_dist = damage_distribution(
            power=80, atk=300, df=200, type_mult=2, stab=1.5, rounding="round"
        )
        self.assertEqual(sum(floor_dist.values()), Fraction(1))
        self.assertEqual(sum(round_dist.values()), Fraction(1))
        # 四舍五入不会让最大值变小
        self.assertGreaterEqual(max(round_dist), max(floor_dist))

    def test_nested_round(self):
        dist = damage_distribution(
            power=80,
            atk=300,
            df=200,
            type_mult=2,
            stab=1.5,
            floor_mode="nested",
            rounding="round",
        )
        self.assertEqual(sum(dist.values()), Fraction(1))
        self.assertEqual(min(dist), 263)

    def test_client_calculator_type_200(self):
        """客户端截图：Lv100/攻100/防100/威力150/克制200%/无本系。

        标准公式主体 = 128；×2（克制 200%）后 217..256，本系再 ×1.5 得 326..384。
        不需要“全局倍率”。
        """
        common = dict(
            power=150,
            atk=100,
            df=100,
            type_mult=2,
            crit_rate=0,
        )
        no_stab = damage_distribution(stab=1, **common)
        self.assertEqual(min(no_stab), 217)
        self.assertEqual(max(no_stab), 256)

        with_stab = damage_distribution(stab=1.5, **common)
        self.assertEqual(min(with_stab), 326)
        self.assertEqual(max(with_stab), 384)

    def test_client_calculator_rejects_wrong_multiplier(self):
        """克制 100%、无本系时范围是 108..128，与截图不符。"""
        dist = damage_distribution(
            power=150, atk=100, df=100, type_mult=1, stab=1, crit_rate=0
        )
        self.assertEqual(min(dist), 108)
        self.assertEqual(max(dist), 128)

    def test_distribution_sums_to_one(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        self.assertEqual(sum(dist.values()), Fraction(1))

    def test_range(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        # 非会心 262..308；会心 524..616
        self.assertEqual(min(dist), 262)
        self.assertEqual(max(dist), 616)

    def test_ko_probability(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        # 非会心需要 roll>=249（7/39），会心必杀
        expected = (1 - CRIT_RATE_DEFAULT) * Fraction(7, 39) + CRIT_RATE_DEFAULT
        self.assertEqual(expected, Fraction(3, 13))
        self.assertEqual(prob_at_least(dist, 300), expected)
        self.assertAlmostEqual(float(expected), 0.230769230, places=6)

    def test_mean_trap(self):
        """期望 302.76 看似必杀 300 血，实际只有 23.1% 斩杀。"""
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        self.assertGreater(float(expected_damage(dist)), 300)
        self.assertLess(float(prob_at_least(dist, 300)), 0.25)

    def test_immunity(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=0, stab=1.5)
        self.assertEqual(dist, {0: Fraction(1)})

    def test_crit_increases_max(self):
        no_crit = damage_distribution(
            power=80, atk=300, df=200, type_mult=2, stab=1.5, crit_rate=0
        )
        with_crit = damage_distribution(
            power=80, atk=300, df=200, type_mult=2, stab=1.5, crit_rate=Fraction(1, 16)
        )
        self.assertEqual(max(no_crit), 308)
        self.assertEqual(max(with_crit), 616)

    def test_damage_for_roll_matches_distribution(self):
        """逐 roll 计算的计数必须与分布完全一致（日志回放的基础）。"""
        from collections import Counter

        kwargs = dict(
            power=80, atk=300, df=200, type_mult=2, stab=1.5, crit_rate=0,
            global_multiplier=2,
        )
        dist = damage_distribution(**kwargs)
        counter = Counter(
            damage_for_roll(
                power=80, atk=300, df=200, roll=roll,
                type_mult=2, stab=1.5, global_multiplier=2,
            )
            for roll in ROLLS
        )
        expected = {dmg: p * len(ROLLS) for dmg, p in dist.items()}
        self.assertEqual({d: Fraction(c) for d, c in counter.items()}, expected)

    def test_damage_for_roll_extremes(self):
        common = dict(
            power=80, atk=300, df=200, type_mult=2, stab=1.5,
            crit_rate=0, global_multiplier=2,
        )
        dist = damage_distribution(**common)
        self.assertEqual(
            damage_for_roll(power=80, atk=300, df=200, roll=min(ROLLS),
                            type_mult=2, stab=1.5, global_multiplier=2),
            min(dist),
        )
        self.assertEqual(
            damage_for_roll(power=80, atk=300, df=200, roll=max(ROLLS),
                            type_mult=2, stab=1.5, global_multiplier=2),
            max(dist),
        )

    def test_damage_for_roll_validation(self):
        with self.assertRaises(ValueError):
            damage_for_roll(power=80, atk=300, df=200, roll=0)
        with self.assertRaises(ValueError):
            damage_for_roll(power=80, atk=300, df=200, roll=256)
        # 免疫与 0 威力
        self.assertEqual(
            damage_for_roll(power=80, atk=300, df=200, roll=217, type_mult=0), 0
        )
        self.assertEqual(damage_for_roll(power=0, atk=300, df=200, roll=217), 0)

    def test_quantile(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        self.assertLessEqual(quantile(dist, Fraction(1, 2)) * 2, max(dist))

    def test_convolve(self):
        dist = damage_distribution(power=40, atk=300, df=200, type_mult=1, stab=1)
        twice = convolve(dist, 2)
        self.assertEqual(sum(twice.values()), Fraction(1))
        self.assertEqual(max(twice), 2 * max(dist))

    def test_summary(self):
        dist = damage_distribution(power=80, atk=300, df=200, type_mult=2, stab=1.5)
        summary = summarize(dist, 320)
        # 非会心最高 306 < 320，只有会心能杀 -> 1/16
        self.assertAlmostEqual(summary.ko_prob, 0.0625, places=6)


if __name__ == "__main__":
    unittest.main()
