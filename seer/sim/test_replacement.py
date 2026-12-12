# -*- coding: utf-8 -*-
"""怀旧服 PvP 规则（用户确认 2026-11-29）：

- 倒下后，倒下方在下一回合与对方**同时**决定“派谁上场 + 新精灵用什么技能”（replace），
  对方可以正常出招或换人，双方互相看不到；
- 技能 PP 全部用完：只能换人或无操作（pass）；
- 50 回合上限：在场精灵体力数值高者胜，相同则面板速度低者胜。
"""

from __future__ import annotations

import random
import unittest

from seer.engine.combatant import Combatant
from seer.engine.paths import ROOT
from seer.engine.pet import load_pet
from seer.sim.battle import PVP_TURN_LIMIT, Battle
from seer.sim.selfplay import greedy_action, play, random_action
from seer.sim.teams import load_teams

PETS = ROOT / "data" / "pets"


def _pet(stem: str) -> Combatant:
    return Combatant.from_pet(load_pet(PETS / f"{stem}.yaml"))


class ReplacementTest(unittest.TestCase):
    def _fainting_battle(self) -> Battle:
        battle = Battle.pvp(_pet("359_布林克克"), [_pet("306_鲁斯王_a"), _pet("303_丽莎布布"), _pet("359_布林克克")], seed=5)
        battle.teams["p2"][0].apply_damage(battle.teams["p2"][0].max_hp - 1)
        battle.step("闪光一击", "水流喷射")
        return battle

    def test_faint_makes_next_turn_a_simultaneous_replace(self):
        battle = self._fainting_battle()
        self.assertEqual(battle.pending_replacement(), ["p2"])
        self.assertEqual(battle.decision_sides(), ["p1", "p2"])  # 双方同时决定
        p2_actions = battle.legal_actions("p2")
        self.assertTrue(all(a["kind"] == "replace" for a in p2_actions))
        self.assertEqual({a["slot"] for a in p2_actions}, {2, 3})
        self.assertEqual(len(p2_actions), 8)  # 2 只 × 4 技能
        p1_kinds = {a["kind"] for a in battle.legal_actions("p1")}
        self.assertEqual(p1_kinds, {"move"})  # p1 只有一只：只能出招

    def test_replace_brings_in_chosen_pet_which_acts_this_turn(self):
        battle = self._fainting_battle()
        turn = battle.turn
        move = battle.teams["p2"][2].moves[0]["name"]
        events = battle.step("闪光一击", {"kind": "replace", "slot": 3, "move": move})
        self.assertEqual(battle.turn, turn + 1)
        self.assertEqual(events[0]["type"], "replacement")
        self.assertEqual(events[0]["to"], 3)
        self.assertEqual(battle.active["p2"], 2)
        self.assertEqual(battle.pending_replacement(), [])
        users = [e["user"] for e in events if e["type"] == "move"]
        self.assertIn("p2", users)  # 新上场的精灵本回合出手
        self.assertEqual(battle.turns[-1]["actions"]["p2"], {"kind": "replace", "slot": 3, "move": move})

    def test_opponent_attack_hits_the_replacement(self):
        battle = self._fainting_battle()
        before = battle.teams["p2"][1].hp
        battle.step("闪光一击", {"kind": "replace", "slot": 2, "move": battle.teams["p2"][1].moves[0]["name"]})
        self.assertLess(battle.teams["p2"][1].hp, before)

    def test_invalid_actions_rejected(self):
        battle = self._fainting_battle()
        with self.assertRaises(ValueError):
            battle.step("闪光一击", "水流喷射")  # 倒下方必须 replace
        with self.assertRaises(ValueError):
            battle.step("闪光一击", {"kind": "replace", "slot": 1, "move": "水流喷射"})  # 已倒下
        fresh = Battle.pvp(_pet("359_布林克克"), [_pet("306_鲁斯王_a"), _pet("303_丽莎布布")], seed=0)
        with self.assertRaises(ValueError):
            fresh.step("闪光一击", {"kind": "replace", "slot": 2, "move": "水流喷射"})  # 没倒下不能 replace

    def test_clone_isolated_from_replacement(self):
        battle = self._fainting_battle()
        clone = battle.clone()
        clone.step("闪光一击", clone.legal_actions("p2")[0])
        self.assertEqual(battle.pending_replacement(), ["p2"])
        self.assertEqual(battle.active["p2"], 0)

    def test_pp_exhausted_allows_switch_or_pass(self):
        battle = Battle.pvp(_pet("359_布林克克"), [_pet("306_鲁斯王_a"), _pet("303_丽莎布布")], seed=0)
        for move in battle.teams["p2"][0].moves:
            move["pp"] = 0
        actions = battle.legal_actions("p2")
        self.assertEqual({a["kind"] for a in actions}, {"switch", "pass"})
        events = battle.step("闪光一击", {"kind": "pass"})
        self.assertTrue(any(e["type"] == "pass" and e["user"] == "p2" for e in events))
        self.assertFalse(any(e["type"] == "move" and e["user"] == "p2" for e in events))

    def test_timeout_higher_hp_wins_then_slower_speed(self):
        a, b = _pet("300_谱尼"), _pet("261_盖亚")
        battle = Battle.pvp([a], [b], seed=0, turn_limit=1)
        battle.teams["p1"][0].hp = 10
        battle.teams["p2"][0].hp = 20
        for team in battle.teams.values():
            for move in team[0].moves:
                move["pp"] = 0
        battle.step({"kind": "pass"}, {"kind": "pass"})
        self.assertEqual(battle.result["winner"], "p2")
        self.assertEqual(battle.result["reason"], "timeout")

        tie = Battle.pvp([_pet("300_谱尼")], [_pet("261_盖亚")], seed=0, turn_limit=1)
        tie.teams["p1"][0].hp = tie.teams["p2"][0].hp = 50
        for team in tie.teams.values():
            for move in team[0].moves:
                move["pp"] = 0
        tie.step({"kind": "pass"}, {"kind": "pass"})
        slower = "p1" if tie.p1.stats["spe"] < tie.p2.stats["spe"] else "p2"
        self.assertEqual(tie.result["winner"], slower)

        # 体力与面板速度都相同时随机决定胜者（不再判平）
        exact = Battle.pvp([_pet("300_谱尼")], [_pet("300_谱尼")], seed=0, turn_limit=1)
        exact.teams["p1"][0].hp = exact.teams["p2"][0].hp = 100
        for team in exact.teams.values():
            for move in team[0].moves:
                move["pp"] = 0
        exact.step({"kind": "pass"}, {"kind": "pass"})
        self.assertIn(exact.result["winner"], ("p1", "p2"))

    def test_pvp_defaults(self):
        battle = Battle.pvp(_pet("300_谱尼"), _pet("261_盖亚"))
        self.assertFalse(battle.auto_replace)
        self.assertEqual(battle.turn_limit, PVP_TURN_LIMIT)
        self.assertEqual(PVP_TURN_LIMIT, 50)

    def test_full_6v6_games_finish_within_limit(self):
        teams = load_teams()
        names = sorted(teams)
        for index in range(20):
            battle = Battle.pvp(teams[names[index % 7]].members, teams[names[(index + 1) % 7]].members, seed=index)
            policy = greedy_action if index % 2 else random_action
            result = play(battle, seed=index, p1_policy=policy, p2_policy=policy)
            self.assertTrue(battle.finished)
            self.assertLessEqual(battle.turn, PVP_TURN_LIMIT)
            self.assertIn(result["result"]["winner"], ("p1", "p2", "draw"))
            if result["result"].get("reason") != "timeout":
                replaced = [e for t in battle.turns for e in t["events"] if e["type"] == "replacement"]
                self.assertGreaterEqual(len(replaced), 5)

    def test_greedy_returns_legal_replace(self):
        battle = self._fainting_battle()
        action = greedy_action(battle, "p2", random.Random(0))
        self.assertIn(action, battle.legal_actions("p2"))


class SwitchInClampTest(unittest.TestCase):
    def test_repeated_switch_in_debuff_is_clamped(self):
        from seer.belief.library import META_DIR, meta_library

        if not META_DIR.exists():
            self.skipTest("没有常见配置库")
        lib = meta_library()
        kaku = lib.most_likely("222").profile
        other = lib.most_likely("300").profile
        from seer.sim.teams import load_teams

        foe = load_teams()["sample_a"].members
        battle = Battle.pvp([kaku, other], foe, seed=0)
        battle.teams["p2"][0].stages.set("atk", -6)
        battle.step({"kind": "switch", "slot": 2}, battle.legal_actions("p2")[0])
        if not battle.finished and not battle.pending["p1"]:
            battle.step({"kind": "switch", "slot": 1}, battle.legal_actions("p2")[0])
        self.assertGreaterEqual(battle.teams["p2"][battle.active["p2"]].stages.get("atk"), -6)


if __name__ == "__main__":
    unittest.main()
