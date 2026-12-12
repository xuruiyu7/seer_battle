# -*- coding: utf-8 -*-
"""S8 赛季 Buff 里原先没执行的几条：奈尼芬多、肯佩德、肯扎特、斯托利亚。"""
from __future__ import annotations

import unittest
from pathlib import Path

from seer.engine.pet import load_pet
from seer.sim.battle import Battle

META = Path(__file__).resolve().parents[2] / "data" / "meta" / "pets"


def pet(stem: str):
    return load_pet(META / f"{stem}.yaml")


def move(battle: Battle, side: str, name: str) -> dict:
    return battle._side(side).move_by_name(name)


@unittest.skipUnless(META.exists(), "需要常见配置库 data/meta/pets")
class NainifenduoTest(unittest.TestCase):
    def setUp(self):
        self.b = Battle.pvp([pet("300_谱尼")], [pet("264_奈尼芬多")], seed=0)
        self.me, self.nai = self.b._side("p1"), self.b._side("p2")

    def test_opponent_heal_is_stolen(self):
        self.me.apply_damage(100)
        self.nai.apply_damage(100)
        pp = move(self.b, "p2", "药剂反噬")["pp"]
        self.assertEqual(pp, 3)
        result = self.b._heal(self.me, 50)
        self.assertEqual(result, -50)
        self.assertEqual(self.me.hp, self.me.max_hp - 150)
        self.assertEqual(self.nai.hp, self.nai.max_hp - 50)
        self.assertEqual(move(self.b, "p2", "药剂反噬")["pp"], 2)

    def test_no_pp_means_normal_heal_and_full_hp_does_not_trigger(self):
        move(self.b, "p2", "药剂反噬")["pp"] = 0
        self.me.apply_damage(100)
        self.assertEqual(self.b._heal(self.me, 50), 50)
        move(self.b, "p2", "药剂反噬")["pp"] = 3
        self.me.hp = self.me.max_hp
        self.assertEqual(self.b._heal(self.me, 50), 0)
        self.assertEqual(move(self.b, "p2", "药剂反噬")["pp"], 3)

    def test_own_heal_is_not_inverted(self):
        self.nai.apply_damage(100)
        self.assertEqual(self.b._heal(self.nai, 40), 40)

    def test_canian_heals_opponent_20_which_gets_stolen_and_restores_pp_at_end_of_turn(self):
        self.me.apply_damage(100)
        self.nai.apply_damage(100)
        move(self.b, "p2", "塞壬极乐")["pp"] = 2
        before = self.me.hp
        self.b.step({"kind": "move", "move": "虚无"}, {"kind": "move", "move": "残念"})
        canian = next(e for e in self.b.turns[-1]["events"] if e.get("move") == "残念")
        self.assertEqual(canian.get("heal_opponent"), -20)  # 回复对方 20 被自己的药剂反噬反转
        self.assertEqual(move(self.b, "p2", "塞壬极乐")["pp"], 3)  # 回合结束全部技能 +1PP
        self.assertLess(self.me.hp, before)

    def test_canian_has_priority(self):
        self.assertEqual(self.nai.priority_of("残念"), 1)


@unittest.skipUnless(META.exists(), "需要常见配置库 data/meta/pets")
class KenpeideTest(unittest.TestCase):
    def test_dark_control_copies_higher_attack_after_being_hit(self):
        b = Battle.pvp([pet("300_谱尼")], [pet("617_肯佩德")], seed=0)
        attacker, ken = b._side("p1"), b._side("p2")
        self.assertEqual(move(b, "p2", "黑暗操控")["pp"], 2)
        b.step({"kind": "move", "move": "圣灵魔闪光"}, {"kind": "move", "move": "黑水守护"})
        if not ken.fainted and any(e.get("dark_control") for e in b.turns[-1]["events"]):
            self.assertEqual(ken.stats["atk"], max(attacker.stats["atk"], attacker.stats["spa"]))
            self.assertEqual(move(b, "p2", "黑暗操控")["pp"], 1)

    def test_dark_control_used_after_passive_spent_last_pp_just_fails(self):
        b = Battle.pvp([pet("300_谱尼")], [pet("617_肯佩德")], seed=0)
        b.oracle = lambda kind, info: {"hit": True, "crit": False, "roll": 217}.get(kind)
        move(b, "p2", "黑暗操控")["pp"] = 1
        b.step({"kind": "move", "move": "圣堂之门"}, {"kind": "move", "move": "黑暗操控"})  # 谱尼更快，先打中触发被动
        used = [e for e in b.turns[-1]["events"] if e.get("move") == "黑暗操控"]
        if not b._side("p2").fainted and used:
            self.assertEqual(used[0].get("failed"), "no_pp")

    def test_black_vortex_heals_only_if_something_was_cleared(self):
        b = Battle.pvp([pet("300_谱尼")], [pet("617_肯佩德")], seed=0)
        ken, foe = b._side("p2"), b._side("p1")
        spec = b._spec_from_effects(ken.buff.override_for("黑色漩涡")["replace_effects"], ken, foe)
        ken.apply_damage(200)
        event = {}
        b._apply_buff_extras("p2", ken, foe, spec, event, 0)
        self.assertNotIn("healed", event)  # 双方都没有攻/防等级变化
        foe.stages.set("atk", 2)
        b._apply_buff_extras("p2", ken, foe, spec, event, 0)
        self.assertEqual(foe.stages.get("atk"), 0)
        self.assertEqual(event.get("healed"), min(ken.max_hp // 2, 200))  # 回 1/2，但不超过已损失的体力


@unittest.skipUnless(META.exists(), "需要常见配置库 data/meta/pets")
class KenzhateTest(unittest.TestCase):
    def test_shunti_blocks_stat_drops_this_turn(self):
        b = Battle.pvp([pet("142_肯扎特")], [pet("160_斯托利亚")], seed=1)
        ken = b._side("p1")
        b.step({"kind": "move", "move": "瞬踢"}, {"kind": "move", "move": "冰雪天"})
        if not ken.fainted:
            self.assertEqual(ken.stages.get("spe"), 0)
            self.assertEqual(ken.stages.get("atk"), 0)
            self.assertNotIn("immune_stat_drop", ken.mods)  # 只管这一回合

    def test_kneel_hits_more_when_hurt_and_keeps_opponent_drops(self):
        b = Battle.pvp([pet("142_肯扎特")], [pet("300_谱尼")], seed=2)
        ken, foe = b._side("p1"), b._side("p2")
        ken.apply_damage(250)
        foe.stages.set("atk", 2)
        foe.stages.set("spe", -1)
        b.step({"kind": "move", "move": "膝撞"}, {"kind": "move", "move": "虚无"})
        knee = next(e for e in b.turns[-1]["events"] if e.get("move") == "膝撞")
        self.assertEqual(knee["hits"], 3)  # 1 + 250//100
        self.assertEqual(foe.stages.get("atk"), 0)  # 强化被消除
        self.assertEqual(foe.stages.get("spe"), -1)  # 弱化保留


@unittest.skipUnless(META.exists(), "需要常见配置库 data/meta/pets")
class StoliaTest(unittest.TestCase):
    def test_frozen_land_power_uses_panel_speed_difference(self):
        b = Battle.pvp([pet("160_斯托利亚")], [pet("300_谱尼")], seed=4)
        sto, foe = b._side("p1"), b._side("p2")
        diff = foe.stats["spe"] - sto.stats["spe"]
        self.assertGreater(diff, 0)
        self.assertEqual(b._power_from_formula("base + min(55, opp_base_spe - self_base_spe)", sto, 145), 145 + min(55, diff))
        foe.stages.set("spe", 2)  # 能力等级不算
        self.assertEqual(b._power_from_formula("base + min(55, opp_base_spe - self_base_spe)", sto, 145), 145 + min(55, diff))
        self.assertEqual(b._power_from_formula("base + min(55, opp_base_spe - self_base_spe)", foe, 145), 145)  # 对方更慢不加

    def test_deep_freeze_heals_by_opponent_speed(self):
        b = Battle.pvp([pet("160_斯托利亚")], [pet("300_谱尼")], seed=3)
        sto, foe = b._side("p1"), b._side("p2")
        sto.apply_damage(300)
        spe = foe.staged("spe")
        before_foe = foe.hp
        b.step({"kind": "move", "move": "深冻"}, {"kind": "move", "move": "虚无"})
        freeze = next(e for e in b.turns[-1]["events"] if e.get("move") == "深冻")
        if freeze.get("hit"):
            self.assertEqual(freeze.get("healed"), min(spe, 300))
            self.assertLessEqual(foe.hp, before_foe - spe // 6)


@unittest.skipUnless(META.exists(), "需要常见配置库 data/meta/pets")
class SacrificeTest(unittest.TestCase):
    def test_soul_entrust_faints_self_and_next_two_attacks_crit(self):
        b = Battle.pvp([pet("755_斯普林特"), pet("125_萨格罗斯")], [pet("261_盖亚"), pet("300_谱尼")], seed=5)
        spr = b._side("p1")
        b.step({"kind": "move", "move": "灵魂寄托"}, {"kind": "move", "move": "群影乱舞"})
        self.assertTrue(spr.fainted)
        self.assertEqual(b.pending_replacement(), ["p1"])
        self.assertEqual(b.team_crit["p1"], 2)
        b.step({"kind": "replace", "slot": 2, "move": "幻魔空牙冲"}, {"kind": "move", "move": "破元闪"})
        self.assertEqual(b.team_crit["p1"], 0)  # 已转移给下一只出战精灵
        if not b.finished and not b.pending_replacement():
            b.step({"kind": "move", "move": "幻魔空牙冲"}, {"kind": "move", "move": "破元闪"})
        attacks = [e for t in b.turns[1:] for e in t["events"] if e.get("user") == "p1" and e.get("type") == "move" and e.get("hit")]
        self.assertTrue(all(e["crit"] for e in attacks[:2]), attacks)
        self.assertEqual(b._side("p1").guaranteed_crit, 2 - min(2, len(attacks)))  # 被挡下的攻击不消耗

    def test_soul_entrust_lost_if_next_pet_faints(self):
        b = Battle.pvp([pet("755_斯普林特"), pet("125_萨格罗斯"), pet("261_盖亚")], [pet("300_谱尼")], seed=7)
        b.oracle = lambda kind, info: {"hit": True, "crit": False, "roll": 230}.get(kind)
        b.step({"kind": "move", "move": "灵魂寄托"}, {"kind": "move", "move": "圣灵魔闪光"})
        # 萨格罗斯上场打 1 下（消耗 1 次必暴，剩 1 次）后倒下
        b.teams["p1"][1].hp = 1
        b.step({"kind": "replace", "slot": 2, "move": "幻魔空牙冲"}, {"kind": "move", "move": "圣灵魔闪光"})
        self.assertTrue(b.teams["p1"][1].fainted)
        self.assertEqual(b.team_crit["p1"], 0)
        # 第三只盖亚上场不应继承剩余的必暴次数
        events = b.step({"kind": "replace", "slot": 3, "move": "破元闪"}, {"kind": "move", "move": "圣灵魔闪光"})
        gaia_move = next(e for e in events if e.get("user") == "p1" and e.get("type") == "move")
        self.assertFalse(gaia_move["crit"])
        self.assertEqual(b._side("p1").guaranteed_crit, 0)

    def test_soul_entrust_preserved_across_status_move(self):
        b = Battle.pvp([pet("755_斯普林特"), pet("125_萨格罗斯")], [pet("300_谱尼")], seed=8)
        b.oracle = lambda kind, info: {"hit": True, "crit": False, "roll": 230}.get(kind)
        b.teams["p1"][0].hp = b.teams["p1"][0].max_hp = 9999
        b.step({"kind": "move", "move": "灵魂寄托"}, {"kind": "move", "move": "圣灵魔闪光"})
        # 萨格罗斯上场先打属性技（魔神功）：2 次必暴次数应完整保留
        b.step({"kind": "replace", "slot": 2, "move": "魔神功"}, {"kind": "move", "move": "圣灵魔闪光"})
        self.assertEqual(b._side("p1").guaranteed_crit, 2)
        ev1 = b.step({"kind": "move", "move": "幻魔空牙冲"}, {"kind": "move", "move": "圣灵魔闪光"})
        self.assertTrue(next(e for e in ev1 if e.get("user") == "p1" and e.get("type") == "move")["crit"])
        self.assertEqual(b._side("p1").guaranteed_crit, 1)

    def test_sacrifice_boosts_next_pet(self):
        from seer.engine.effects import parse_effect

        spec = parse_effect("消耗自身全部体力(体力降到0)，使下一只出战精灵的速度和命中能力提升1个等级")
        self.assertTrue(spec["self_faint"])
        self.assertEqual(spec["next_pet_stages"], {"spe": 1, "acc": 1})
        b = Battle.pvp([pet("755_斯普林特"), pet("125_萨格罗斯")], [pet("261_盖亚")], seed=6)
        b.next_pet_stages["p1"] = {"spe": 1, "acc": 1}
        b._side("p1").apply_damage(10_000)
        b._resolve_faints()
        b.step({"kind": "replace", "slot": 2, "move": "幻魔空牙冲"}, {"kind": "move", "move": "群影乱舞"})
        self.assertEqual(b._side("p1").stages.get("spe"), 1)
        self.assertEqual(b.next_pet_stages["p1"], {})


if __name__ == "__main__":
    unittest.main()
