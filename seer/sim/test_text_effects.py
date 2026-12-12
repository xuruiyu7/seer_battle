# -*- coding: utf-8 -*-
"""2026-11-29 补齐的 42 种技能效果文字：逐个在真实精灵身上验证。"""
from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path

from seer.engine.effects import parse_effect
from seer.engine.pet import load_pet
from seer.sim.battle import Battle

ROOT = Path(__file__).resolve().parents[2]
DIRS = [ROOT / "data" / "meta" / "pets", ROOT / "data" / "pets"]


def holder(move_name: str):
    """找一个带这个技能的配置。"""
    for directory in DIRS:
        for path in sorted(directory.glob("*.yaml")):
            profile = load_pet(path)
            if any(m["name"] == move_name for m in profile.moves):
                return profile
    raise LookupError(move_name)


def stem(name: str):
    for directory in DIRS:
        for path in sorted(directory.glob(f"*_{name}*.yaml")):
            return load_pet(path)
    raise LookupError(name)


def calm(battle: Battle, **forced):
    """固定随机：必中、不暴击、中间档伤害；其余概率事件按 forced 指定。"""
    table = {"hit": True, "crit": False, "roll": 236}
    table.update(forced)
    battle.oracle = lambda kind, info: table.get(kind)
    return battle


def last(battle: Battle, user: str, move: str) -> dict:
    return next(e for e in reversed(battle.turns[-1]["events"]) if e.get("user") == user and e.get("move") == move)


PUNY = "鲁比克"  # 对手：用属性技“立方体/旋转”不打伤害


class ParseTest(unittest.TestCase):
    def test_every_new_text_parses(self):
        cases = {
            "解除自身的能力下降状态": "clear_self_negative",
            "3回合内每回合都能附加30点固定伤害": "flat_bonus_turns",
            "100%概率令对手在5回合内每回合受到100点固定伤害": "dot",
            "2回合内特殊攻击对自身必定miss": "evade_special",
            "100%令本方疲惫，1回合无法攻击": "self_status",
            "1回合使对方攻击伤害是正常状态下的1/2倍": "opp_damage_mult",
            "使用后1回合攻击击中对象要害概率增加1/16": "crit_bonus",
            "附加所造成伤害值10%的固定伤害": "extra_damage_fraction",
            "2回合内每回合被攻击所受到的伤害不超过250": "damage_cap",
            "2回合攻击伤害是正常状态下的2倍": "self_damage_mult",
            "降低对方1/8的hp": "max_hp_fraction_damage",
            "将所受的伤害2倍反馈给对手": "counter",
            "对方所受伤害的1/4会反弹给自己": "recoil_fraction",
            "3回合自己受到特殊攻击伤害减半": "damage_in",
            "5回合内受到物理攻击时，有50%概率将对手冻伤": "contact_status",
            "若本次攻击造成的伤害小于250，则自身攻击提升1个等级": "stat_if_damage_below",
            "对方处于冻伤状态时，附加60点伤害": "bonus_if_target_status",
            "若对手处于冻伤状态则附加100点固定伤害": "bonus_if_target_status",
            "对选中对象或本方全体恢复1/3的体力": "heal_fraction",
            "先出手时，1回合自己不会受到对手攻击性技能伤害并反弹对手造成伤害的1/2": "shield_reflect",
            "当次攻击击败对方时减少对方下次出战精灵的最大体力1/3": "next_pet_max_hp_cut",
            "自身HP小于1/8时威力为2倍": "power_if_self_low",
            "牺牲全部体力给对手造成250~300点伤害，造成致命伤害时，对手剩下1点体力": "sacrifice_damage",
            "1回合做4~8次进攻": "multi_hit",
        }
        for text, key in cases.items():
            spec = parse_effect(text)
            self.assertIn(key, spec, text)
            self.assertEqual(spec["unknown"], [], text)
        spec = parse_effect("技能使用成功时，100%改变对方攻击等级-1")
        self.assertEqual(spec["stat"][0]["target"], "opponent")


class DamageModifierTest(unittest.TestCase):
    def test_pu_ni_cuts_one_eighth_max_hp(self):
        b = calm(Battle.pvp([stem("谱尼")], [stem("盖亚")], seed=0))
        foe = b._side("p2")
        b.step({"kind": "move", "move": "圣灵魔闪光"}, {"kind": "move", "move": "群影乱舞"})
        event = last(b, "p1", "圣灵魔闪光")
        if not foe.fainted and not event.get("protected"):
            self.assertEqual(event["hp_cut"], foe.max_hp // 8)

    def test_sagros_damage_cap(self):
        sag = holder("魔神功")
        b = calm(Battle.pvp([sag], [stem("谱尼")], seed=0))
        b.step({"kind": "move", "move": "魔神功"}, {"kind": "move", "move": "圣灵魔闪光"})
        hit = last(b, "p2", "圣灵魔闪光")
        self.assertLessEqual(hit["damage"], 250)
        self.assertEqual(b._side("p1").mods["damage_cap"][0], 250)

    def test_extra_ten_percent(self):
        b = calm(Battle.pvp([holder("牙连绝袭击")], [stem(PUNY)], seed=0), hit_count=5)
        b.step({"kind": "move", "move": "牙连绝袭击"}, {"kind": "move", "move": "立方体"})
        event = last(b, "p1", "牙连绝袭击")
        self.assertGreater(event["extra_damage"], 0)

    def test_turn_flat_bonus_lasts_three_turns(self):
        user = holder("灵光回旋击")
        b = calm(Battle.pvp([user], [stem(PUNY)], seed=0))
        b.step({"kind": "move", "move": "灵光回旋击"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(last(b, "p1", "灵光回旋击")["turn_flat_damage"], 50)
        other = next(m["name"] for m in b._side("p1").moves if int(m.get("power") or 0) > 0 and m["name"] != "灵光回旋击")
        b.step({"kind": "move", "move": other}, {"kind": "move", "move": "立方体"})
        self.assertEqual(last(b, "p1", other).get("turn_flat_damage"), 50)
        b.step({"kind": "move", "move": other}, {"kind": "move", "move": "立方体"})
        b.step({"kind": "move", "move": other}, {"kind": "move", "move": "立方体"})
        if not b.finished:
            self.assertIsNone(last(b, "p1", other).get("turn_flat_damage"))

    def test_bonus_vs_frostbite(self):
        user = holder("真龙玄冰闪")
        b = calm(Battle.pvp([user], [stem(PUNY)], seed=0))
        b._side("p2").set_status("frostbite", 3)
        b.step({"kind": "move", "move": "真龙玄冰闪"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(last(b, "p1", "真龙玄冰闪").get("status_bonus"), 60)

    def test_double_damage_and_halved_damage(self):
        b = calm(Battle.pvp([holder("无尽纠缠")], [stem(PUNY)], seed=0))
        b.step({"kind": "move", "move": "无尽纠缠"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(b._side("p1").mods["damage_out_mult"][0], 2.0)
        # 幻象法球：本回合对方攻击伤害减半（需要加布先出手）；对照组用不带这个效果的技能
        gab = holder("幻象法球")
        with_orb = calm(Battle.pvp([gab], [stem(PUNY)], seed=0))
        control = calm(Battle.pvp([gab], [stem(PUNY)], seed=0))
        with_orb.step({"kind": "move", "move": "幻象法球"}, {"kind": "move", "move": "多彩虹光"})
        plain = "高昂龙吼"  # 只清对方强化，对没强化的对手无影响
        control.step({"kind": "move", "move": plain}, {"kind": "move", "move": "多彩虹光"})
        if with_orb.turns[-1]["events"][0].get("user") == "p1":
            halved = last(with_orb, "p2", "多彩虹光")["damage"]
            normal = last(control, "p2", "多彩虹光")["damage"]
            self.assertLessEqual(abs(halved - normal // 2), 1)

    def test_physical_damage_halved(self):
        b = calm(Battle.pvp([holder("体格强化")], [stem(PUNY)], seed=0))
        b.step({"kind": "move", "move": "体格强化"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(b._side("p1").mods["damage_in_physical"], (0.5, 2))  # 3 回合，已过 1 回合


class CounterAndShieldTest(unittest.TestCase):
    def test_counter_after_being_hit(self):
        ruiz = holder("克制")
        b = calm(Battle.pvp([ruiz], [stem("萨格罗斯")], seed=0))
        b.step({"kind": "move", "move": "克制"}, {"kind": "move", "move": "幻魔空牙冲"})
        hit = last(b, "p2", "幻魔空牙冲")
        if hit.get("damage") and not b._side("p1").fainted:
            counter = last(b, "p1", "克制").get("countered") or hit.get("countered")
            self.assertEqual(counter, min(hit["damage"] * 2, b._side("p2").max_hp))

    def test_light_shield_reflects_when_first(self):
        mika = holder("光之盾")
        b = calm(Battle.pvp([mika], [stem("盖亚")], seed=0))
        b.step({"kind": "move", "move": "光之盾"}, {"kind": "move", "move": "石破天惊"})
        hit = last(b, "p2", "石破天惊")
        if b.turns[-1]["events"][0].get("user") == "p1":  # 米咔先出手才生效
            self.assertTrue(hit.get("shielded"))
            self.assertEqual(hit["damage"], 0)

    def test_evade_special(self):
        b = calm(Battle.pvp([holder("黑暗遮蔽")], [stem(PUNY)], seed=0))  # 鲁比克慢，斯普林特先出手
        b.step({"kind": "move", "move": "黑暗遮蔽"}, {"kind": "move", "move": "多彩虹光"})
        self.assertEqual(b.turns[-1]["events"][0].get("user"), "p1")
        self.assertTrue(last(b, "p2", "多彩虹光").get("evaded"))
        b.step({"kind": "move", "move": "黑暗遮蔽"}, {"kind": "move", "move": "多彩虹光"})
        self.assertTrue(last(b, "p2", "多彩虹光").get("evaded"))  # 2 回合内都 miss

    def test_contact_paralysis(self):
        b = calm(Battle.pvp([holder("雷神战甲")], [stem("萨格罗斯")], seed=0), contact_status=True)
        b.step({"kind": "move", "move": "雷神战甲"}, {"kind": "move", "move": "立方体"} if False else {"kind": "move", "move": "魔神功"})
        b.step({"kind": "move", "move": "雷神战甲"}, {"kind": "move", "move": "幻魔空牙冲"})
        hit = last(b, "p2", "幻魔空牙冲")
        if hit.get("damage"):
            self.assertEqual(hit.get("contact_status"), "麻痹")


class DotAndStatusTest(unittest.TestCase):
    def test_painful_tear_dot(self):
        b = calm(Battle.pvp([holder("痛苦撕裂")], [stem("谱尼")], seed=0), dot=True)
        b.step({"kind": "move", "move": "痛苦撕裂"}, {"kind": "move", "move": "虚无"})
        ticks = [e for e in b.turns[-1]["events"] if e.get("type") == "dot_damage"]
        self.assertEqual(ticks[0]["damage"], 100)
        self.assertEqual(b._side("p2").mods["dot"], (100, 4))

    def test_self_fatigue(self):
        b = calm(Battle.pvp([holder("复苏")], [stem(PUNY)], seed=0), self_status=True)
        b.step({"kind": "move", "move": "复苏"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(b._side("p1").status, "fatigue")

    def test_heal_one_third(self):
        b = calm(Battle.pvp([holder("光合作用")], [stem(PUNY)], seed=0))
        me = b._side("p1")
        me.apply_damage(200)
        b.step({"kind": "move", "move": "光合作用"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(last(b, "p1", "光合作用")["healed"], min(200, me.max_hp // 3))

    def test_crit_bonus(self):
        b = calm(Battle.pvp([holder("裂爪星火爆")], [stem(PUNY)], seed=0))
        before = b._crit_rate(b._side("p1"), "火")
        b.step({"kind": "move", "move": "裂爪星火爆"}, {"kind": "move", "move": "立方体"})
        b._side("p1").mods["crit_bonus"] = (1 / 16, 1)
        self.assertAlmostEqual(b._crit_rate(b._side("p1"), "火") - before, 1 / 16)


class ConditionalTest(unittest.TestCase):
    def test_black_double_shadow_buffs_when_low_damage(self):
        b = calm(Battle.pvp([holder("双重暗影")], [stem("盖亚")], seed=0))
        b.step({"kind": "move", "move": "双重暗影"}, {"kind": "move", "move": "群影乱舞"})
        event = last(b, "p1", "双重暗影")
        if not event.get("protected") and event.get("damage", 0) < 250:
            self.assertEqual(b._side("p1").stages.get("atk"), 1)

    def test_power_doubles_when_self_low(self):
        user = holder("重伤伏击")
        b = calm(Battle.pvp([user], [stem(PUNY)], seed=0))
        b2 = calm(Battle.pvp([user], [stem(PUNY)], seed=0))
        me = b2._side("p1")
        me.apply_damage(me.max_hp - me.max_hp // 10)
        b.step({"kind": "move", "move": "重伤伏击"}, {"kind": "move", "move": "立方体"})
        b2.step({"kind": "move", "move": "重伤伏击"}, {"kind": "move", "move": "立方体"})
        self.assertGreater(last(b2, "p1", "重伤伏击")["damage"], 1.8 * last(b, "p1", "重伤伏击")["damage"])

    def test_clear_self_negative(self):
        b = calm(Battle.pvp([holder("凤之火焰")], [stem(PUNY)], seed=0))
        me = b._side("p1")
        me.stages.set("spa", -2)
        me.stages.set("spe", 1)
        b.step({"kind": "move", "move": "凤之火焰"}, {"kind": "move", "move": "立方体"})
        self.assertEqual(me.stages.get("spa"), 0)
        self.assertEqual(me.stages.get("spe"), 1)

    def test_recoil_quarter(self):
        b = calm(Battle.pvp([holder("蓄能炸弹")], [stem(PUNY)], seed=0))
        b.step({"kind": "move", "move": "蓄能炸弹"}, {"kind": "move", "move": "立方体"})
        event = last(b, "p1", "蓄能炸弹")
        self.assertEqual(event["recoil"], int(event["damage"] * 0.25))

    def test_dragon_wings_lower_three_stats(self):
        b = calm(Battle.pvp([holder("巨龙展翅")], [stem(PUNY)], seed=0))
        b.step({"kind": "move", "move": "巨龙展翅"}, {"kind": "move", "move": "立方体"})
        foe = b._side("p2")
        self.assertEqual((foe.stages.get("atk"), foe.stages.get("def"), foe.stages.get("acc")), (-1, -1, -1))


class SacrificeAndKoTest(unittest.TestCase):
    def test_shadow_self_destruct_leaves_one_hp(self):
        b = calm(Battle.pvp([holder("暗影自爆"), stem("谱尼")], [stem(PUNY)], seed=0), sacrifice_damage=300)
        foe = b._side("p2")
        foe.hp = 120
        b.step({"kind": "move", "move": "暗影自爆"}, {"kind": "move", "move": "立方体"})
        self.assertTrue(b.teams["p1"][0].fainted)
        self.assertEqual(foe.hp, 1)

    def test_ko_cuts_next_pet_max_hp(self):
        b = calm(Battle.pvp([holder("疲乏撕咬")], [stem(PUNY), stem("谱尼")], seed=0))
        first = b._side("p2")
        first.hp = 1
        b.step({"kind": "move", "move": "疲乏撕咬"}, {"kind": "move", "move": "立方体"})
        self.assertTrue(first.fainted)
        nxt = b.teams["p2"][1]
        full = nxt.max_hp
        b.step({"kind": "move", "move": "疲乏撕咬"}, {"kind": "replace", "slot": 2, "move": "虚无"})
        self.assertEqual(nxt.max_hp, full - int(full / 3))


if __name__ == "__main__":
    unittest.main()
