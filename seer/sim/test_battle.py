#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seer.sim 的黄金测试。

运行（在 seer-ai-plan/ 下）：
    python -m unittest seer.sim.test_battle -v
"""

from __future__ import annotations

import json
import shutil
import copy
import unittest
from pathlib import Path

from seer.engine import Combatant, load_buffs, load_pet
from seer.sim import Action, Battle

ROOT = Path(__file__).resolve().parents[2]
PETS = ROOT / "data" / "pets"
BUFFS = ROOT / "data" / "custom_buffs.json"
ARTIFACTS = ROOT / "_test_artifacts"


def make_battle(seed: int = 7) -> Battle:
    p1 = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
    p2 = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
    return Battle(p1, p2, seed=seed, battle_id="test-001")


class TestBattleCore(unittest.TestCase):
    def test_reset_and_observe(self):
        battle = make_battle()
        state = battle.observe()
        self.assertEqual(state["turn"], 0)
        self.assertFalse(state["finished"])
        self.assertEqual(state["p1"]["hp"], {"max": 424, "current": 424})
        self.assertEqual(state["p2"]["hp"], {"max": 420, "current": 420})

    def test_step_resolves_and_logs(self):
        battle = make_battle()
        # 用低威力技能，避免一击必杀导致第二个动作被跳过
        events = battle.step("闪光一击", "水流喷射")
        self.assertEqual(battle.turn, 1)
        self.assertEqual(len(events), 2)
        self.assertEqual(len(battle.turns), 1)
        entry = battle.turns[0]
        self.assertIn("state_after", entry)
        # 至少有一边掉血
        state = battle.observe()
        self.assertLess(state["p1"]["hp"]["current"] + state["p2"]["hp"]["current"], 424 + 420)

    def test_events_have_replayable_roll(self):
        from damage_model import ROLLS

        battle = make_battle()
        events = battle.step("闪光一击", "水流喷射")
        damaging = [e for e in events if e["damage"] > 0]
        self.assertTrue(damaging)
        for event in damaging:
            self.assertIn(event["roll"], ROLLS)
            self.assertIn(event["hit"], (True, False))
            self.assertIn(event["crit"], (True, False))

    def test_miss_records_zero_damage(self):
        battle = make_battle()
        battle.p1.move_by_name("闪光一击")["accuracy"] = 0  # 必失
        events = battle.step("闪光一击", "水流喷射")
        event = next(e for e in events if e["user"] == "p1")
        self.assertFalse(event["hit"])
        self.assertEqual(event["damage"], 0)

    def test_pp_exhausted_raises(self):
        battle = make_battle()
        battle.p1.move_by_name("闪光一击")["pp"] = 0
        with self.assertRaises(ValueError):
            battle.step("闪光一击", "水流喷射")

    def test_special_move_uses_spa_spd(self):
        """特殊技能用特攻/特防，物理技能用攻击/防御。"""
        def run(category: str) -> int:
            attacker = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
            defender = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
            attacker.move_by_name("惊涛骇浪")["category"] = category
            battle = Battle(attacker, defender, seed=21)
            events = battle.step("惊涛骇浪", "闪光一击")
            return next(
                e["damage"]
                for e in events
                if e["type"] == "move" and e.get("user") == "p1"
            )

        # 鲁斯王特攻 318 / 布林克克特防 200，明显高于物攻 248 / 物防 224
        self.assertGreater(run("special"), run("physical"))

    def test_clone_is_independent(self):
        battle = make_battle()
        clone = battle.clone()
        clone.step("混沌潮汐", "惊涛骇浪")
        self.assertEqual(battle.turn, 0)
        self.assertEqual(clone.turn, 1)

    def test_action_dataclass(self):
        self.assertEqual(Action.from_value("混沌潮汐"), Action(kind="move", move="混沌潮汐"))
        self.assertEqual(
            Action.from_value({"kind": "move", "move": "惊涛骇浪"}),
            Action(kind="move", move="惊涛骇浪"),
        )

    def test_battle_ends_and_rejects_extra_step(self):
        battle = make_battle(seed=3)
        for _ in range(60):
            if battle.finished:
                break
            battle.step("混沌潮汐", "惊涛骇浪")
        self.assertTrue(battle.finished)
        self.assertIn(battle.result["winner"], {"p1", "p2", "draw"})
        with self.assertRaises(RuntimeError):
            battle.step("混沌潮汐", "惊涛骇浪")


class TestPriority(unittest.TestCase):
    def test_buff_priority_goes_first(self):
        """501 巴斯特速度 307 < 907 巴贝特 328，但土遁击 buff 先制+1，应先手。"""
        rules = load_buffs(BUFFS)
        slow = Combatant.from_pet(load_pet(PETS / "501_巴斯特.yaml"), rules[501])
        fast = Combatant.from_pet(load_pet(PETS / "907_巴贝特.yaml"))
        battle = Battle(slow, fast, seed=1)
        events = battle.step("土遁击", "高能水炮")
        self.assertEqual(events[0]["user"], "p1")
        self.assertEqual(events[0]["move"], "土遁击")


class TestTeamBattle(unittest.TestCase):
    def test_auto_switch_after_faint(self):
        """鲁斯王被打倒后，对方自动换上第二只（丽莎布布），战斗继续。"""
        blk = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        rusu = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        lisa = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))
        battle = Battle(blk, [rusu, lisa], seed=5)
        # 让鲁斯王只剩 1 血，保证本回合被打倒
        battle.teams["p2"][0].apply_damage(battle.teams["p2"][0].max_hp - 1)
        events = battle.step("闪光一击", "水流喷射")
        self.assertTrue(any(e["type"] == "forced_switch" for e in events))
        state = battle.observe()
        self.assertEqual(state["p2"]["species"], "303")
        self.assertEqual(state["p2"]["active"], 2)

    def test_explicit_switch_takes_the_hit(self):
        """换人消耗回合：换上来的精灵挨打，原精灵不掉血。"""
        blk = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        puni = Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))
        rusu = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        battle = Battle([blk, puni], [rusu], seed=6)
        hp_before = battle.teams["p1"][0].hp
        events = battle.step({"kind": "switch", "slot": 2}, "水流喷射")
        self.assertEqual(battle.active["p1"], 1)
        self.assertEqual(battle.teams["p1"][0].hp, hp_before)
        self.assertLess(battle.p1.hp, battle.p1.max_hp)
        self.assertTrue(any(e["type"] == "switch" for e in events))

    def test_switch_to_fainted_raises(self):
        blk = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        puni = Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))
        rusu = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        battle = Battle([blk, puni], [rusu], seed=7)
        battle.teams["p1"][1].apply_damage(10_000)
        with self.assertRaises(ValueError):
            battle.step({"kind": "switch", "slot": 2}, "水流喷射")

    def test_struggle_when_all_pp_empty(self):
        """所有技能无 PP 且无替补时，允许挣扎式出手而不是报错。"""
        battle = make_battle(seed=15)
        for move in battle.p1.moves:
            move["pp"] = 0
        actions = battle.legal_actions("p1")
        self.assertEqual(len(actions), 1)
        battle.step(actions[0], "水流喷射")

    def test_passive_crit_rate_override(self):
        """“全部攻击技能暴击率 100%”：每一击都是会心。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=25,
        )
        battle.p1.passives = ({"kind": "crit_rate_override", "value": 1.0, "scope": "all_attacks"},)
        events = battle.step("闪光一击", "水流喷射")
        self.assertTrue(next(e["crit"] for e in events if e.get("user") == "p1" and "damage" in e))

    def test_crit_clears_positive_matching_defense_after_damage(self):
        """会心：本次伤害仍计入对方防御强化，结算后清空对方对应正防御强化（物消物防、特消特防，保留负弱化）。"""
        # 1. 物攻会心（闪光一击）：打 def+2 / spd+2 → 伤害按 def+2 算，之后 def 归 0、spd 保留 +2
        b_crit = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=10,
        )
        b_crit.p1.guaranteed_crit = 1
        b_crit.p2.stages.set("def", 2)
        b_crit.p2.stages.set("spd", 2)
        b_crit.p2.hp = b_crit.p2.max_hp = 5000
        ev_boosted = b_crit.step("闪光一击", "花草能量")
        hit_boosted = next(e for e in ev_boosted if e.get("user") == "p1" and "damage" in e)
        self.assertTrue(hit_boosted["crit"])
        self.assertEqual(hit_boosted.get("crit_cleared_stat"), "def")
        self.assertEqual(b_crit.p2.stages.get("def"), 0)
        self.assertEqual(b_crit.p2.stages.get("spd"), 2)

        # 对照：def=0 同种子会心伤害应明显高于 def+2（证明本次伤害未无视防御）
        b_zero = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=10,
        )
        b_zero.p1.guaranteed_crit = 1
        b_zero.p2.hp = b_zero.p2.max_hp = 5000
        ev_zero = b_zero.step("闪光一击", "花草能量")
        dmg_zero = next(e["damage"] for e in ev_zero if e.get("user") == "p1" and "damage" in e)
        self.assertLess(hit_boosted["damage"], dmg_zero)

        # 2. 特攻会心（金光绿叶）：打 def+2 / spd+2 → spd 归 0、def 保留 +2
        b_sp = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=11,
        )
        b_sp.p2.guaranteed_crit = 1
        b_sp.p1.stages.set("def", 2)
        b_sp.p1.stages.set("spd", 2)
        b_sp.p1.hp = b_sp.p1.max_hp = 5000
        ev_sp = b_sp.step("闪光一击", "金光绿叶")
        hit_sp = next(e for e in ev_sp if e.get("user") == "p2" and "damage" in e)
        self.assertEqual(hit_sp.get("crit_cleared_stat"), "spd")
        self.assertEqual(b_sp.p1.stages.get("spd"), 0)
        self.assertEqual(b_sp.p1.stages.get("def"), 2)

        # 3. 对方防御为负等级（弱化）时保留弱化，不重置回 0
        b_neg = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=12,
        )
        b_neg.p1.guaranteed_crit = 1
        b_neg.p2.stages.set("def", -2)
        b_neg.p2.hp = b_neg.p2.max_hp = 5000
        b_neg.step("闪光一击", "花草能量")
        self.assertEqual(b_neg.p2.stages.get("def"), -2)

    def test_passive_heal_to_full_on_zero_damage(self):
        """攻击未造成伤害且自身存活时回满体力。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
             Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=26,
        )
        battle.p1.passives = ({"kind": "heal_to_full_on_zero_damage"},)
        for member in battle.teams["p2"]:
            member.passives = ({"kind": "first_non_stab_immunity", "uses": 1},)
        battle.p1.apply_damage(150)
        events = battle.step("闪光一击", {"kind": "switch", "slot": 2})
        hit = next(e for e in events if e.get("user") == "p1" and "damage" in e)
        self.assertEqual(hit["damage"], 0)
        self.assertTrue(hit.get("healed_full"))
        self.assertEqual(battle.p1.hp, battle.p1.max_hp)

    def test_passive_damage_reduction_gender(self):
        """面对雄性对手 40% 减伤：伤害约为无减伤的 60%。"""
        def hit(male: bool) -> int:
            battle = Battle(
                [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
                [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
                seed=24,
            )
            battle.p1.gender = "male" if male else "female"
            battle.p2.passives = (
                {"kind": "damage_reduction", "value": 0.4,
                 "condition": {"opponent_gender": "male"}},
            )
            events = battle.step("闪光一击", "水流喷射")
            return next(e["damage"] for e in events if e.get("user") == "p1" and "damage" in e)

        reduced = hit(True)
        full = hit(False)
        self.assertAlmostEqual(reduced / full, 0.6, delta=0.08)

    def test_passive_on_switch_in(self):
        """登场被动：卡库式登场让对方攻击/特攻 -1（战斗开始即触发）。"""
        card = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        card.passives = (
            {
                "kind": "on_switch_in",
                "effects": [
                    {"kind": "stat_stage", "target": "opponent", "stat": "atk", "delta": -1},
                    {"kind": "stat_stage", "target": "opponent", "stat": "spa", "delta": -1},
                ],
            },
        )
        battle = Battle(
            [card],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=23,
        )
        self.assertEqual(battle.p2.stages.get("atk"), -1)
        self.assertEqual(battle.p2.stages.get("spa"), -1)

    def test_passive_first_non_stab_immunity(self):
        """第一次非本系伤害免疫，第二次正常吃伤害。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=22,
        )
        battle.p2.passives = ({"kind": "first_non_stab_immunity", "uses": 1},)
        first = battle.step("闪光一击", "水流喷射")
        self.assertEqual(next(e["damage"] for e in first if e.get("user") == "p1" and "damage" in e), 0)
        second = battle.step("闪光一击", "水流喷射")
        self.assertGreater(
            next(e["damage"] for e in second if e.get("user") == "p1" and "damage" in e), 0
        )

    def test_passive_damage_reflect(self):
        """反伤 50%：攻击方掉一半伤害的血。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=20,
        )
        battle.p2.passives = ({"kind": "damage_reflect", "value": 0.5},)
        hp_before = battle.p1.hp
        events = battle.step("闪光一击", "水流喷射")
        hit = next(e for e in events if e.get("user") == "p1" and e.get("damage"))
        taken = sum(e["damage"] for e in events if e.get("user") == "p2" and e.get("damage"))
        self.assertEqual(hit["reflect"], int(hit["damage"] * 0.5))
        self.assertEqual(battle.p1.hp, hp_before - taken - hit["reflect"])

    def test_passive_damage_multiplier(self):
        """被动“全部攻击伤害提高 30%”应让同一 roll 的伤害约 ×1.3。"""
        def hit(passive: bool) -> int:
            battle = Battle(
                [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
                [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
                seed=19,
            )
            if passive:
                battle.p1.passives = (
                    {"kind": "damage_multiplier", "value": 1.3, "scope": "all_attacks"},
                )
            events = battle.step("闪光一击", "水流喷射")
            return next(e["damage"] for e in events if e.get("user") == "p1" and e.get("damage"))

        base = hit(False)
        boosted = hit(True)
        self.assertGreaterEqual(boosted / base, 1.25)
        self.assertLessEqual(boosted / base, 1.35)

    def test_passive_priority_vs_status(self):
        """被动“对中毒目标先制+2”应改变出手顺序。"""
        from seer.engine.combatant import Combatant

        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=18,
        )
        battle.p1.passives = (
            {"kind": "priority_vs_status", "condition": {"target_status": "poison"}, "value": 2},
        )
        battle.p2.set_status("poison")
        events = battle.step("混沌潮汐", "水流喷射")
        moves = [e["move"] for e in events if e.get("damage") and e.get("move")]
        self.assertTrue(moves)
        self.assertEqual(moves[0], "混沌潮汐")

    def test_double_switch_means_no_attacks(self):
        """双方都换人时，本回合不产生攻击。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
             Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
             Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))],
            seed=16,
        )
        events = battle.step({"kind": "switch", "slot": 2}, {"kind": "switch", "slot": 2})
        self.assertFalse([e for e in events if e["type"] == "damage"])

    def test_priority_move_hits_incoming_pet(self):
        """换人先结算，对手的先制技能打的是刚上场的精灵。"""
        battle = Battle(
            [Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
             Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))],
            [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))],
            seed=17,
        )
        hp_before = battle.p1.hp
        battle.step({"kind": "switch", "slot": 2}, "水流喷射")
        self.assertLess(battle.p1.hp, hp_before)
        self.assertEqual(battle.teams["p1"][0].hp, battle.teams["p1"][0].max_hp)

    def test_buff_move_overrides_applied(self):
        """专属 buff：深冻 pp=5、先制+1，冰雪天替换为全属性弱化。"""
        boss = Combatant.from_pet(load_pet(PETS / "160_精灵头目.yaml"))
        self.assertIsNotNone(boss.buff)
        self.assertEqual(boss.buff.name, "斯托利亚")
        self.assertEqual(boss.move_by_name("深冻")["pp"], 5)
        battle = Battle([boss], [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))], seed=40)
        battle.step({"kind": "move", "move": "冰雪天"}, {"kind": "move", "move": "水流喷射"})
        stages = battle.p2.stages.as_dict()
        self.assertEqual(stages["spe"], -2)
        self.assertEqual(stages["spa"], -1)
        self.assertEqual(battle.p1.stages.get("spa"), 1)

    def test_buff_frostbite_heals_and_damages(self):
        """深冻：按对方速度回血 + 1/6 固定伤害 + 冻伤（命中时）。"""
        for seed in range(10):
            boss = Combatant.from_pet(load_pet(PETS / "160_精灵头目.yaml"))
            battle = Battle([boss], [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))], seed=seed)
            battle.p1.apply_damage(200)
            before = battle.p1.hp
            events = battle.step({"kind": "move", "move": "深冻"}, {"kind": "move", "move": "惊涛骇浪"})
            hit = next(e for e in events if e.get("user") == "p1")
            if hit["hit"] and not battle.p1.fainted:
                self.assertGreater(battle.p1.hp, before - 100)
                self.assertTrue(
                    battle.p2.has_status("frostbite")
                    or any(e.get("type") == "status_damage" and e.get("status") == "frostbite" for e in events)
                )
                self.assertGreater(hit["damage"], 0)
                return
        self.fail("10 个种子都没命中")

    def test_buff_add_effects_burn_and_recoil(self):
        """洛吉拉斯烈焰冲撞：附加灼伤（1–3回合算上本回合） + 1/4 反伤。"""
        luo = Combatant.from_pet(load_pet(PETS / "037_洛吉拉斯.yaml"))
        battle = Battle([luo], [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))], seed=43)
        before = battle.p1.hp
        events = battle.step({"kind": "move", "move": "烈焰冲撞"}, {"kind": "move", "move": "水流喷射"})
        hit = next(e for e in events if e.get("user") == "p1" and e.get("type") == "move")
        self.assertTrue(
            battle.p2.has_status("burn")
            or any(e.get("type") == "status_damage" and e.get("user") == "p2" and e.get("status") == "burn" for e in events)
        )
        self.assertLess(battle.p1.hp, before - int(hit.get("damage", 0)) + 1)
        self.assertGreater(hit.get("recoil", 0), 0)

    def test_buff_heal_per_turn(self):
        """艾克里桑幻化千鸟：持续 2 回合每回合回 30。"""
        ekc = Combatant.from_pet(load_pet(PETS / "429_艾克里桑.yaml"))
        battle = Battle([ekc], [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))], seed=44)
        battle.step({"kind": "move", "move": "幻化千鸟"}, {"kind": "move", "move": "水流喷射"})
        self.assertEqual(battle.p1.mods.get("heal_per_turn"), 30)
        hp_before = battle.p1.hp
        battle.step({"kind": "move", "move": "幻化千鸟"}, {"kind": "move", "move": "水流喷射"})
        self.assertTrue(any(e.get("type") == "buff_heal" for e in battle.turns[-1]["events"]))

    def test_power_formulas(self):
        """三种 power_formula 求值。"""
        boss = Combatant.from_pet(load_pet(PETS / "160_精灵头目.yaml"))
        battle = Battle([boss], [Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))], seed=45)
        self.assertEqual(battle._power_from_formula("iv * 5", battle.p1, 100), int(battle.p1.profile.iv or 0) * 5)
        self.assertEqual(
            battle._power_from_formula("max_hp / 2 + iv", battle.p1, 100),
            int(battle.p1.max_hp / 2 + int(battle.p1.profile.iv or 0)),
        )
        value = battle._power_from_formula("base + min(55, opp_base_spe - self_base_spe)", battle.p1, 145)
        self.assertGreaterEqual(value, 145)

    def test_all_buff_moves_execute(self):
        """覆盖率：所有“有精灵数据”的 buff 技能都能在战斗里结算，不抛异常。"""
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        rules = json.loads((root / "data" / "custom_buffs.json").read_text(encoding="utf-8"))["rules"]
        pets = {path.stem.split("_")[0]: path for path in (root / "data" / "pets").glob("*.yaml")}
        dummy = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        tested = 0
        for rule in rules:
            pet_path = pets.get(str(rule["id"]))
            if pet_path is None:
                continue
            pet = load_pet(pet_path)
            names = {move["name"] for move in pet.moves}
            for override in rule.get("move_overrides") or []:
                if override["move"] not in names:
                    continue
                battle = Battle([Combatant.from_pet(pet)], [copy.deepcopy(dummy)], seed=46, ignore_pp=True)
                battle.step(
                    {"kind": "move", "move": override["move"]},
                    {"kind": "move", "move": "水流喷射"},
                )
                tested += 1
        self.assertGreaterEqual(tested, 15)

    def test_buff_override_priority(self):
        """深冻先制+1：对手用普通技能时应先出手。"""
        boss = Combatant.from_pet(load_pet(PETS / "160_精灵头目.yaml"))
        battle = Battle([boss], [Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))], seed=42)
        before = battle.p2.hp
        battle.step({"kind": "move", "move": "深冻"}, {"kind": "move", "move": "惊涛骇浪"})
        self.assertLess(battle.p2.hp, before)

    def test_switch_resets_stages(self):
        """换下后能力等级清零（再上场不保留强化）。"""
        blk = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        puni = Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))
        rusu = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        battle = Battle([blk, puni], [rusu], seed=14)
        battle.step("海妖之力", "水流喷射")
        self.assertEqual(battle.p1.stages.get("atk"), 2)
        battle.step({"kind": "switch", "slot": 2}, "水流喷射")
        self.assertEqual(battle.teams["p1"][0].stages.get("atk"), 0)

    def test_team_log_lists_all_members(self):
        blk = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        puni = Combatant.from_pet(load_pet(PETS / "300_谱尼.yaml"))
        rusu = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        battle = Battle([blk, puni], [rusu], seed=8)
        log = battle.to_log()
        self.assertEqual([m["species"] for m in log["teams"]["p1"]], ["359", "300"])
        self.assertEqual(len(log["teams"]["p2"]), 1)


class TestStatusInBattle(unittest.TestCase):
    def test_poison_ticks_at_end_of_turn(self):
        battle = make_battle(seed=1)
        battle.p1.set_status("poison")
        hp_before = battle.p1.hp
        events = battle.step("闪光一击", "水流喷射")
        self.assertTrue(
            any(e["type"] == "status_damage" and e["user"] == "p1" for e in events)
        )
        # 至少掉了中毒的 53 点（外加可能挨打）
        self.assertLessEqual(battle.p1.hp, hp_before - 53)
        self.assertEqual(battle.observe()["p1"]["status"], "poison")

    def test_stage_speed_changes_order(self):
        """359 速度 217，+1 级后 325.5，超过 306 的 241，先手。"""
        p1 = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        p2 = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        p1.stages.set("spe", 1)
        battle = Battle(p1, p2, seed=3)
        events = battle.step("闪光一击", "水流喷射")
        self.assertEqual(events[0]["user"], "p1")

    def test_paralysis_skips_turn(self):
        """麻痹 = 跳过若干回合无法行动（不是减速）。"""
        battle = make_battle(seed=2)
        battle.p1.set_status("paralysis", turns=1)
        events = battle.step("闪光一击", "水流喷射")
        p1_events = [e for e in events if e.get("user") == "p1"]
        self.assertTrue(p1_events)
        self.assertEqual(p1_events[0]["type"], "status_skip")
        self.assertEqual(p1_events[0]["reason"], "paralysis")
        self.assertEqual(battle.p1.status, "none")

    def test_sleep_skips_turn_then_wakes_on_hit(self):
        """睡眠先跳过一次行动，随后被攻击命中解除。"""
        p1 = Combatant.from_pet(load_pet(PETS / "907_巴贝特.yaml"))  # 速度 328，先手
        p2 = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        p1.set_status("sleep", turns=2)
        battle = Battle(p1, p2, seed=4)
        events = battle.step("高能水炮", "惊涛骇浪")
        p1_events = [e for e in events if e.get("user") == "p1"]
        self.assertTrue(p1_events)
        self.assertEqual(p1_events[0]["type"], "status_skip")
        self.assertEqual(p1_events[0]["reason"], "sleep")
        self.assertEqual(battle.p1.status, "none")  # 被 p2 命中后解除

    def test_switch_clears_status_and_turn_effects(self):
        """换下场后异常状态、能力变化与回合类效果全部清零。"""
        p1_a = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        p1_b = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        p2 = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))
        battle = Battle.pvp([p1_a, p1_b], [p2], seed=0)
        outgoing = battle.teams["p1"][0]
        outgoing.set_status("paralysis", turns=2)
        outgoing.stages.set("atk", 2)
        outgoing.mods["damage_out_mult"] = (2.0, 2)
        outgoing.regen_turns = 2
        battle.step({"kind": "switch", "slot": 2}, "花草能量")
        self.assertEqual(outgoing.status, "none")
        self.assertEqual(outgoing.status_turns, 0)
        self.assertEqual(outgoing.stages.get("atk"), 0)
        self.assertEqual(outgoing.mods, {})
        self.assertEqual(outgoing.regen_turns, 0)

    def test_sleep_wakes_on_fixed_damage(self):
        """睡眠受到任何伤害（含非攻击固伤/持续伤害）都会立刻醒。"""
        p1 = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        p2 = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        p1.set_status("sleep", turns=2)
        p1.apply_damage(10)
        self.assertEqual(p1.status, "none")

    def test_burn_halves_physical_damage(self):
        clean = make_battle(seed=10)
        clean_events = clean.step("闪光一击", "水流喷射")
        clean_damage = next(e["damage"] for e in clean_events if e.get("user") == "p1")

        burned = make_battle(seed=10)
        burned.p1.set_status("burn")
        burn_events = burned.step("闪光一击", "水流喷射")
        burn_damage = next(e["damage"] for e in burn_events if e.get("user") == "p1")

        self.assertLess(burn_damage, clean_damage)

    def test_leech_heals_opponent(self):
        battle = make_battle(seed=11)
        battle.p1.apply_damage(100)  # 留出回血空间
        battle.p2.set_status("leech")
        hp_start = battle.p1.hp
        events = battle.step("闪光一击", "水流喷射")
        p1_hit = next(
            e for e in events if e["type"] == "move" and e.get("user") == "p2"
        )["damage"]
        leech = next(
            e for e in events if e["type"] == "status_damage" and e["user"] == "p2"
        )
        self.assertGreater(leech["healed"], 0)
        self.assertEqual(battle.p1.hp, min(battle.p1.max_hp, hp_start - p1_hit + leech["healed"]))

    def test_burn_halves_special_and_frostbite_does_not(self):
        """烧伤减双攻（特攻也减半），冻伤不减攻。"""
        clean = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
            seed=20,
        )
        d_clean = next(e["damage"] for e in clean.step("金光绿叶", "海妖之力") if e.get("user") == "p1" and "damage" in e)

        burned = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
            seed=20,
        )
        burned.p1.set_status("burn", turns=2)
        d_burn = next(e["damage"] for e in burned.step("金光绿叶", "海妖之力") if e.get("user") == "p1" and "damage" in e)

        frost = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
            seed=20,
        )
        frost.p1.set_status("frostbite", turns=2)
        d_frost = next(e["damage"] for e in frost.step("金光绿叶", "海妖之力") if e.get("user") == "p1" and "damage" in e)

        self.assertLess(d_burn, d_clean * 0.6)
        self.assertEqual(d_frost, d_clean)

    def test_statuses_stack_and_poison_refreshes_only(self):
        """不同异常叠加生效；再次中毒只刷新回合不翻倍；受伤害只解除睡眠不清除烧伤。"""
        b = make_battle(seed=30)
        b.p1.hp = b.p1.max_hp = 800
        b.p1.add_status("burn", turns=2)
        b.p1.add_status("poison", turns=1)
        b.p1.add_status("poison", turns=3)  # 只刷新回合，不翻倍
        self.assertEqual(b.p1.active_statuses(), {"burn": 2, "poison": 3})

        events = b.step("海妖之力", "随风逐浪")
        dot_events = [e for e in events if e["type"] == "status_damage" and e["user"] == "p1"]
        self.assertEqual({e["status"] for e in dot_events}, {"burn", "poison"})
        for e in dot_events:
            self.assertEqual(e["damage"], 100)  # 各扣 1/8，中毒不翻倍
        self.assertEqual(b.p1.active_statuses(), {"burn": 1, "poison": 2})

        # 睡眠与烧伤叠加时，受到伤害只醒睡眠、保留烧伤
        b.p1.add_status("sleep", turns=2)
        b.p1.apply_damage(10)
        self.assertFalse(b.p1.has_status("sleep"))
        self.assertTrue(b.p1.has_status("burn"))

    def test_status_ticks_on_opponent_switch_and_leech_heals_new_pet(self):
        """对手换人时，我方烧伤/中毒/寄生照常扣血；对方寄生时，我方新换上场精灵也会回血。"""
        p1_a = Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml"))
        p1_b = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))
        p2_a = Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml"))
        p2_b = Combatant.from_pet(load_pet(PETS / "504_菲尼克斯.yaml"))
        b = Battle.pvp([p1_a, p1_b], [p2_a, p2_b], seed=31)
        b.teams["p1"][1].apply_damage(150)
        b.p2.add_status("leech", turns=3)
        b.p2.add_status("burn", turns=2)
        hp_b_before = b.teams["p1"][1].hp
        events = b.step({"kind": "switch", "slot": 2}, "随风逐浪")
        dot_p2 = [e for e in events if e["type"] == "status_damage" and e["user"] == "p2"]
        self.assertEqual({e["status"] for e in dot_p2}, {"leech", "burn"})
        leech_ev = next(e for e in dot_p2 if e["status"] == "leech")
        self.assertEqual(leech_ev["healer"], "p1")
        self.assertGreater(b.teams["p1"][1].hp, hp_b_before)

    def test_zero_type_immunity_blocks_effects_and_preserves_crit(self):
        """0× 属性免疫：不造成伤害、不消耗必暴、不触发命中后附加效果。"""
        er = Combatant.from_pet(load_pet(PETS / "421_厄尔塞拉.yaml"))  # 光系 奇幻光芒（30%异常）
        lisa = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))  # 草系免疫光系 0×
        b = Battle([er], [lisa], seed=32)
        b.p1.guaranteed_crit = 1
        events = b.step("奇幻光芒", "花草能量")
        hit = next(e for e in events if e.get("user") == "p1" and e.get("type") == "move")
        self.assertTrue(hit.get("immune"))
        self.assertEqual(hit["damage"], 0)
        self.assertEqual(b.p1.guaranteed_crit, 1)  # 未消耗必暴
        self.assertEqual(b.p2.active_statuses(), {})  # 未挂异常

    def test_speed_tie_simultaneous_ababab_and_late_switch_first(self):
        """同速规则：同时上场首回合随机、后续 ABABAB 交替；后换上场第一回合先手，随后 ABABAB 交替。"""
        # 1. 同时上场：连打 4 回合应严格 ABAB
        p1 = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))
        p2 = Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))
        b = Battle.pvp([p1], [p2], seed=50)
        firsts = []
        for _ in range(4):
            ev = b.step("花草能量", "花草能量")
            firsts.append(next(e["user"] for e in ev if e["type"] == "move"))
        self.assertEqual(firsts[0], firsts[2])
        self.assertEqual(firsts[1], firsts[3])
        self.assertNotEqual(firsts[0], firsts[1])

        # 2. p2 后换上场：下一回合（第 2 回合）应由 p2 先手，第 3 回合 p1 先手，第 4 回合 p2 先手
        t1 = [Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml"))]
        t2 = [
            Combatant.from_pet(load_pet(PETS / "359_布林克克.yaml")),
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
        ]
        b2 = Battle.pvp(t1, t2, seed=51)
        b2.step("花草能量", {"kind": "switch", "slot": 2})
        seq = []
        for _ in range(3):
            ev = b2.step("花草能量", "花草能量")
            seq.append(next(e["user"] for e in ev if e["type"] == "move"))
        self.assertEqual(seq, ["p2", "p1", "p2"])


class TestMoveEffects(unittest.TestCase):
    def test_self_stat_buff(self):
        battle = make_battle(seed=1)
        battle.step("海妖之力", "水流喷射")
        self.assertEqual(battle.p1.stages.get("atk"), 2)

    def test_full_heal(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "504_菲尼克斯.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=2,
        )
        battle.p1.apply_damage(200)
        before = battle.p1.hp
        battle.step("凤之磐涅", "水流喷射")
        self.assertGreater(battle.p1.hp, before)

    def test_status_move(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "587_墨杜萨.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=3,
        )
        battle.step("石化之视", "水流喷射")
        self.assertEqual(battle.p2.status, "petrify")

    def test_protect(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "504_菲尼克斯.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=4,
        )
        battle.step("火焰护身", "水流喷射")
        self.assertEqual(battle.p1.protect_turns, 2)

    def test_multi_hit(self):
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "760_炎魔.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=5,
        )
        events = battle.step("天罚", "水流喷射")
        event = next(e for e in events if e["type"] == "move" and e["user"] == "p1")
        self.assertGreaterEqual(event["hits"], 4)


    def test_golden_leaf_regen(self):
        """金光绿叶：3 回合每回合回 1/10 最大体力。"""
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=13,
        )
        battle.p1.apply_damage(200)
        start = battle.p1.hp
        events = battle.step("金光绿叶", "水流喷射")
        regen = [e for e in events if e["type"] == "regen" and e["user"] == "p1"]
        self.assertTrue(regen)
        self.assertEqual(regen[0]["healed"], battle.p1.max_hp // 10)
        self.assertEqual(battle.p1.regen_turns, 2)

    def test_leech_expires_after_duration(self):
        """寄生种子：每回合吸 1/8 并回血，5 回合（或指定回合）后消失。"""
        battle = Battle(
            Combatant.from_pet(load_pet(PETS / "303_丽莎布布.yaml")),
            Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
            seed=12,
        )
        battle.p2.set_status("leech", 2)
        max_hp = battle.p2.max_hp
        events = battle.step("花草能量", "水流喷射")
        leech = [e for e in events if e["type"] == "status_damage" and e["user"] == "p2"]
        self.assertTrue(leech)
        self.assertEqual(leech[0]["damage"], max_hp // 8)
        self.assertEqual(battle.p2.status_turns, 1)
        battle.step("花草能量", "水流喷射")
        self.assertEqual(battle.p2.status, "none")
        events = battle.step("花草能量", "水流喷射")
        self.assertFalse(
            any(e["type"] == "status_damage" and e["user"] == "p2" for e in events)
        )

    def test_always_hit_ignores_accuracy_drop(self):
        """必中技能（炫彩神力、S8 极寒之地）在命中 -6 下仍 100% 命中，不受降命中影响。"""
        for seed in range(20):
            b1 = Battle(
                Combatant.from_pet(load_pet(PETS / "804_迪符特.yaml")),
                Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
                seed=seed,
            )
            b1.p1.stages.set("acc", -6)
            events = b1.step("炫彩神力", "水流喷射")
            hit = next(e for e in events if e.get("user") == "p1" and e.get("type") == "move")
            self.assertTrue(hit["hit"], f"seed={seed}")
            self.assertEqual(hit["accuracy"], 100.0)

            b2 = Battle(
                Combatant.from_pet(load_pet(PETS / "160_精灵头目.yaml")),
                Combatant.from_pet(load_pet(PETS / "306_鲁斯王_a.yaml")),
                seed=seed,
            )
            b2.p1.stages.set("acc", -6)
            events2 = b2.step("极寒之地", "水流喷射")
            hit2 = next(e for e in events2 if e.get("user") == "p1" and e.get("type") == "move")
            self.assertTrue(hit2["hit"], f"seed={seed}")
            self.assertEqual(hit2["accuracy"], 100.0)

    def test_probabilistic_fixed_damage_not_guaranteed(self):
        """10% 概率额外附加 100 固伤的技能（如水果盛宴）不能变成 100% 必加。"""
        from seer.play.explain import _move_expected_damage
        from seer.play.server import load_profile

        g = load_profile("pets:947_超级果然多")
        p = load_profile("meta:1055_佩罗姆")
        dmgs = []
        for seed in range(25):
            b = Battle.pvp([g], [p], seed=seed)
            ev = next(e for e in b.step("水果盛宴", "干扰弹") if e.get("user") == "p1" and e.get("type") == "move")
            if ev["hit"] and not ev.get("crit"):
                dmgs.append(ev["damage"])
        self.assertTrue(any(d < 180 for d in dmgs), f"水果盛宴不暴击时多数回合应低于 180 伤害：{dmgs}")
        b0 = Battle.pvp([g], [p], seed=0)
        d_fruit, _ = _move_expected_damage(b0, "p1", b0.p1, b0.p2, b0.p1.move_by_name("水果盛宴"))
        d_thorn, _ = _move_expected_damage(b0, "p1", b0.p1, b0.p2, b0.p1.move_by_name("荆棘突刺"))
        self.assertGreater(d_thorn, d_fruit)

    def test_kraken_tsunami_ko_debuffs_next_opponent(self):
        """克拉肯【海啸】击败对手后，应令对方下一只登场精灵特攻 -1。"""
        from seer.play.server import load_profile

        kraken = load_profile("pets:570_克拉肯")
        foe1 = load_profile("meta:950_闪光伊娃丝")
        foe2 = load_profile("meta:315_卡鲁耶克")
        b = Battle.pvp([kraken], [foe1, foe2], seed=42)
        b.p2.hp = 10
        events = b.step("海啸", "炫光飞舞")
        hit = next(e for e in events if e.get("user") == "p1" and e.get("type") == "move")
        self.assertTrue(b.p2.fainted)
        self.assertEqual(hit.get("opponent_next_stages"), {"spa": -1})
        self.assertEqual(b.next_pet_stages["p2"], {"spa": -1})
        self.assertEqual(b.p2.stages.get("spa"), 0)

        # 对手换上第二只精灵后，应立刻吃到特攻 -1 并清空暂存
        b.apply({"p1": {"kind": "move", "move": "海啸"}, "p2": {"kind": "replace", "slot": 2, "move": "异界幻象"}})
        self.assertEqual(b.active["p2"], 1)
        self.assertEqual(b.p2.stages.get("spa"), -1)
        self.assertEqual(b.next_pet_stages["p2"], {})


class TestLogFormat(unittest.TestCase):
    def setUp(self):
        self.battle = make_battle()
        self.battle.step("闪光一击", "水流喷射")

    def test_to_log_matches_appendix_c(self):
        log = self.battle.to_log()
        for key in ("battle_id", "data_version", "seed", "teams", "turns", "result"):
            self.assertIn(key, log)
        self.assertEqual(log["teams"]["p1"][0]["species"], "359")
        turn = log["turns"][0]
        self.assertEqual(turn["turn"], 1)
        self.assertIn("actions", turn)
        self.assertIn("events", turn)
        self.assertIn("state_after", turn)

    def test_write_jsonl_roundtrip(self):
        ARTIFACTS.mkdir(exist_ok=True)
        path = ARTIFACTS / "battle_test.jsonl"
        try:
            self.battle.write_jsonl(path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["battle_id"], "test-001")
        finally:
            shutil.rmtree(ARTIFACTS, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
