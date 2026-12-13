#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seer.engine 的黄金测试。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.engine.test_engine -v
"""

from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path

from seer.engine import (
    GLOBAL_MULTIPLIER,
    Combatant,
    apply_stat_mods,
    designed_rules,
    distribution_summary,
    ko_probability,
    load_buffs,
    load_pet,
    load_pets,
    move_damage,
)
from seer.engine.damage import stab_multiplier

ROOT = Path(__file__).resolve().parents[2]
PETS = ROOT / "data" / "pets"
BUFFS = ROOT / "data" / "custom_buffs.json"


class TestPetProfile(unittest.TestCase):
    def test_load_359(self):
        pet = load_pet(PETS / "359_布林克克.yaml")
        self.assertEqual(pet.id, "359")
        self.assertEqual(pet.name, "布林克克")
        self.assertEqual(len(pet.moves), 4)
        self.assertEqual(pet.level, 100)

    def test_computed_stats_match_actual(self):
        """359 的六项实测应与引擎重算一致（校准后的公式）。"""
        pet = load_pet(PETS / "359_布林克克.yaml")
        self.assertEqual(pet.stat_mismatches(), {})
        self.assertEqual(pet.computed_stats()["atk"], 369)

    def test_all_pets_load_and_match(self):
        """全部 49 只都能加载；差额已归入 stat_bonus，重算应与面板一致。"""
        pets = load_pets(PETS)
        self.assertEqual(len(pets), 49)
        anomalies = {name: pet.stat_mismatches() for name, pet in pets.items() if pet.stat_mismatches()}
        self.assertEqual(anomalies, {})

    def test_stat_bonus_applied(self):
        """798 的红色 +20 记在 stat_bonus，重算后应与面板一致。"""
        pet = load_pet(PETS / "798_卡修斯.yaml")
        self.assertEqual(pet.stat_bonus, {"def": 20, "spd": 20})
        computed = pet.computed_stats()
        self.assertEqual(computed["def"], pet.actual_stats["def"])
        self.assertEqual(computed["spd"], pet.actual_stats["spd"])

    def test_level_99_pet(self):
        pet = load_pet(PETS / "318_卡鲁克斯.yaml")
        self.assertEqual(pet.level, 99)
        self.assertEqual(pet.computed_stats()["atk"], 330)


class TestDamageDefault(unittest.TestCase):
    def test_default_global_multiplier_is_one(self):
        """PVP 默认倍率 1（×2 尚未被实战证实，见主文档 3.3 的两种解释）。"""
        self.assertEqual(GLOBAL_MULTIPLIER, 1)
        dist = move_damage(power=150, atk=100, df=100, type_mult=1, stab=1, crit_rate=0)
        self.assertEqual(min(dist), 108)
        self.assertEqual(max(dist), 128)

    def test_calculator_screenshot_is_type_200(self):
        """计算器截图 217..256 = 克制 200%，不是全局倍率。"""
        dist = move_damage(
            power=150, atk=100, df=100, type_mult=2, stab=1, crit_rate=0,
            global_multiplier=1,
        )
        self.assertEqual(min(dist), 217)
        self.assertEqual(max(dist), 256)

    def test_defense_buff_halves_incoming_damage(self):
        """迪符特 +1 特攻炫彩：丽莎特防 303→454→606 时 299–351 → 200–235 → 150–177。"""
        base = move_damage(power=150, atk=559, df=303, type_mult=1.0, stab=1.5, crit_rate=0)
        buffed = move_damage(power=150, atk=559, df=454, type_mult=1.0, stab=1.5, crit_rate=0)
        stacked = move_damage(power=150, atk=559, df=606, type_mult=1.0, stab=1.5, crit_rate=0)
        self.assertEqual((min(base), max(base)), (299, 351))
        self.assertEqual((min(buffed), max(buffed)), (200, 235))
        self.assertEqual((min(stacked), max(stacked)), (150, 177))

    def test_stab_single_and_dual_type(self):
        """本系：单属性匹配 1.5；双属性任一匹配都是 1.5，不匹配 1.0。"""
        self.assertEqual(stab_multiplier("水", ("水",)), 1.5)
        self.assertEqual(stab_multiplier("普通", ("水",)), 1.0)
        self.assertEqual(stab_multiplier("火", ("火", "超能")), 1.5)
        self.assertEqual(stab_multiplier("超能", ("火", "超能")), 1.5)
        self.assertEqual(stab_multiplier("水", ("火", "超能")), 1.0)
        self.assertEqual(stab_multiplier("?", ("水",)), 1.0)
        self.assertEqual(stab_multiplier("水龙", ("水", "龙")), 1.5)
        self.assertEqual(stab_multiplier("战斗火", ("战斗", "火")), 1.5)
        self.assertEqual(stab_multiplier("水龙", ("水",)), 1.0)

    def test_ko_probability_monotonic(self):
        low = ko_probability(power=80, atk=300, df=200, hp=200, type_mult=1, stab=1)
        high = ko_probability(power=80, atk=300, df=200, hp=100, type_mult=1, stab=1)
        self.assertLessEqual(low, high)
        self.assertGreater(high, 0)

    def test_summary_fields(self):
        summary = distribution_summary(
            power=80, atk=300, df=200, target_hp=300, type_mult=2, stab=1.5
        )
        self.assertGreater(summary.maximum, summary.minimum)
        self.assertIsInstance(summary.ko_prob_fraction, Fraction)


class TestBuffs(unittest.TestCase):
    def test_load_32_rules_and_designed(self):
        rules = load_buffs(BUFFS)
        self.assertEqual(len(rules), 32)
        self.assertEqual(len(designed_rules(rules.values())), 7)  # 2026-11-29 实现了肯扎特、斯托利亚、奈尼芬多、肯佩德

    def test_stat_mod_applies_to_hp(self):
        rules = load_buffs(BUFFS)
        pet = load_pet(PETS / "359_布林克克.yaml")
        combatant = Combatant.from_pet(pet, rules[18])
        self.assertEqual(combatant.max_hp, pet.actual_stats["hp"] + 30)
        self.assertEqual(combatant.stats["hp"], combatant.max_hp)

    def test_move_override_sets_priority(self):
        rules = load_buffs(BUFFS)
        pet = load_pet(PETS / "501_巴斯特.yaml")
        combatant = Combatant.from_pet(pet, rules[501])
        self.assertEqual(combatant.priority_of("土遁击"), 1)
        self.assertEqual(combatant.priority_of("风沙漩涡"), 0)

    def test_apply_stat_mods_does_not_mutate(self):
        rules = load_buffs(BUFFS)
        stats = {"hp": 100, "atk": 10, "def": 10, "spa": 10, "spd": 10, "spe": 10}
        result = apply_stat_mods(stats, rules[18])
        self.assertEqual(stats["hp"], 100)
        self.assertEqual(result["hp"], 130)


class TestCombatant(unittest.TestCase):
    def test_damage_and_faint(self):
        pet = load_pet(PETS / "359_布林克克.yaml")
        combatant = Combatant.from_pet(pet)
        dealt = combatant.apply_damage(100)
        self.assertEqual(dealt, 100)
        self.assertFalse(combatant.fainted)
        combatant.apply_damage(10_000)
        self.assertTrue(combatant.fainted)
        self.assertEqual(combatant.hp, 0)

    def test_heal_caps_at_max(self):
        pet = load_pet(PETS / "359_布林克克.yaml")
        combatant = Combatant.from_pet(pet)
        combatant.apply_damage(50)
        self.assertEqual(combatant.heal(10_000), 50)
        self.assertEqual(combatant.hp, combatant.max_hp)

    def test_stage_rounding_and_accuracy_multiplier(self):
        from seer.engine.stages import accuracy_multiplier

        pet = load_pet(PETS / "359_布林克克.yaml")
        c = Combatant.from_pet(pet)
        c.stats["atk"] = 301
        c.stages.set("atk", -1)
        # 301 * 2 / 3 = 200.666... 向上取整为 201
        self.assertEqual(c.staged("atk"), 201)
        c.stages.set("atk", -3)
        # 301 * 2 / 5 = 120.4 向上取整为 121
        self.assertEqual(c.staged("atk"), 121)
        c.stages.set("atk", 1)
        # 301 * 3 / 2 = 451.5 向下取整为 451
        self.assertEqual(c.staged("atk"), 451)

        self.assertAlmostEqual(accuracy_multiplier(1), 1.5)
        self.assertAlmostEqual(accuracy_multiplier(2), 2.0)
        self.assertAlmostEqual(accuracy_multiplier(6), 4.0)
        self.assertAlmostEqual(accuracy_multiplier(-1), 0.85)
        self.assertAlmostEqual(accuracy_multiplier(-2), 0.70)
        self.assertAlmostEqual(accuracy_multiplier(-3), 0.55)
        self.assertAlmostEqual(accuracy_multiplier(-4), 0.45)
        self.assertAlmostEqual(accuracy_multiplier(-5), 0.35)
        self.assertAlmostEqual(accuracy_multiplier(-6), 0.25)


if __name__ == "__main__":
    unittest.main()
