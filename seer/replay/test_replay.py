# -*- coding: utf-8 -*-
"""回放校验自检：引擎自己打出的记录必须全部通过；篡改后必须被发现。"""

from __future__ import annotations

import copy
import unittest

from seer.engine.combatant import Combatant
from seer.engine.pet import load_pet
from seer.replay.record import RecordError, from_battle, parse_text, to_text
from seer.replay.validate import resolve_pet, validate
from seer.sim.battle import Battle
from seer.sim.selfplay import greedy_action, play, random_action

TEAMS = [
    ["300", "306_鲁斯王_a", "359", "303", "587", "907"],
    ["125", "804", "274", "429", "216", "570"],
    ["501", "142", "626", "070", "760", "804"],
    ["299", "309", "315", "403", "498", "601"],
]


def _engine_record(team1, team2, seed, policy):
    battle = Battle.pvp(
        [Combatant.from_pet(load_pet(resolve_pet(r))) for r in team1],
        [Combatant.from_pet(load_pet(resolve_pet(r))) for r in team2],
        seed=seed,
    )
    play(battle, seed=seed, p1_policy=policy, p2_policy=policy)
    return from_battle(battle, {"p1": team1, "p2": team2})


class ReplayTest(unittest.TestCase):
    def test_engine_generated_records_all_pass(self):
        damage_checks = 0
        for index in range(8):
            team1, team2 = TEAMS[index % 4], TEAMS[(index + 1) % 4]
            policy = greedy_action if index % 2 else random_action
            record = _engine_record(team1, team2, seed=index, policy=policy)
            # 走一遍文本格式，确保写出/读入无损
            record = parse_text(to_text(record))
            report = validate(record)
            self.assertEqual(report.failures, [], f"seed={index}: {report.failures[:3]}")
            self.assertIsNone(report.stopped_at)
            damage_checks += report.summary()["by_kind"].get("damage", {}).get("ok", 0)
        self.assertGreater(damage_checks, 50)

    def test_tampered_damage_is_detected(self):
        record = _engine_record(TEAMS[0], TEAMS[1], seed=1, policy=greedy_action)
        tampered = copy.deepcopy(record)
        target = None
        for turn in tampered["turns"]:
            for action in turn["actions"]:
                if action["kind"] == "move" and (action.get("damage") or 0) > 50:
                    target = (turn["turn"], action)
                    break
            if target:
                break
        self.assertIsNotNone(target)
        target[1]["damage"] += 997  # 不可能的伤害
        report = validate(tampered)
        kinds = {(c.turn, c.kind) for c in report.failures}
        self.assertIn((target[0], "damage"), kinds)

    def test_text_format_parses_example(self):
        text = """
        # 示例
        p1: 300 359
        p2: 125 804
        1 p1 圣灵魔闪光 292
        1 p2 水流喷射 112 会心
        2 p1 换 2
        2 p2 山崩裂 miss
        3 p1 闪光一击 401 状态=麻痹
        3 p2 替补 2
        3 hp p1=300 p2=1200
        """
        record = parse_text(text)
        self.assertEqual(record["teams"]["p1"], ["300", "359"])
        t1, t2, t3 = record["turns"]
        self.assertTrue(t1["actions"][1]["crit"])
        self.assertEqual({k: v for k, v in t2["actions"][0].items() if k != "line"}, {"side": "p1", "kind": "switch", "slot": 2})
        self.assertTrue(t2["actions"][1]["miss"])
        self.assertEqual(t3["actions"][0]["status"], "麻痹")
        self.assertEqual(t3["hp"], {"p1": 300, "p2": 1200})

    def test_bad_lines_rejected(self):
        with self.assertRaises(RecordError):
            parse_text("p1: 300\np2: 125\n1 p3 技能 10\n")
        with self.assertRaises(RecordError):
            parse_text("p1: 300\np2: 125\n1 p1 技能 10 奇怪标记\n")
        with self.assertRaises(RecordError):
            parse_text("p1: 300\n1 p1 技能 10\n")


if __name__ == "__main__":
    unittest.main()
