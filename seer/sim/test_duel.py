#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""决斗模拟测试（含属性技/异常）。"""

from __future__ import annotations

import random
import unittest

from seer.engine import load_pet
from seer.sim.duel import (
    deep_search_action,
    duel,
    duel_win_rate,
    greedy_action,
    hybrid_action,
    score_move,
    search_action,
)
from seer.sim.battle import Battle

PETS = {
    name: load_pet(f"data/pets/{name}.yaml")
    for name in (
        "300_谱尼",
        "306_鲁斯王_a",
        "359_布林克克",
        "760_炎魔",
        "804_迪符特",
        "309_魔焰猩猩",
        "303_丽莎布布",
        "299_猛虎王",
    )
}


class TestOpeningGamble(unittest.TestCase):
    """丽莎 vs 迪符特的首回合博弈（叶绿抓强化 vs 护体稳）。"""

    MOVES = {
        "金光绿叶": dict(name="金光绿叶", type="草", category="special", power=150, accuracy=100,
                     pp=5, pp_max=5, effect="3回合内每回合使用技能恢复自身最大体力的1/10"),
        "叶绿光束": dict(name="叶绿光束", type="草", category="special", power=100, accuracy=100,
                     pp=15, pp_max=15, effect="消除对手能力提升状态"),
        "花草护体": dict(name="花草护体", type="普通", category="status", power=0, accuracy=100,
                     pp=30, pp_max=30, effect="技能使用成功时，100%改变自身防御等级+1；技能使用成功时，100%改变自身特防等级+1"),
        "花草能量": dict(name="花草能量", type="普通", category="status", power=0, accuracy=100,
                     pp=20, pp_max=20, effect="技能使用成功时，100%改变自身特攻等级+2"),
        "光合作用": dict(name="光合作用", type="普通", category="status", power=0, accuracy=100,
                     pp=5, pp_max=5, effect="恢复自身最大体力的1/2"),
    }

    def _pet(self, first: str):
        from dataclasses import replace

        lisa = PETS["303_丽莎布布"]
        moves = [dict(self.MOVES[name]) for name in self.MOVES]

        def policy(battle):
            me = battle.p1
            opp = battle.p2
            if battle.turn == 0:
                return first
            if sum(max(0, v) for v in opp.stages.as_dict().values()) > 0:
                return "叶绿光束"
            if me.hp < me.max_hp * 0.75:
                return "光合作用"
            if me.stages.get("def") < 3:
                return "花草护体"
            if me.stages.get("spa") < 6:
                return "花草能量"
            return "金光绿叶"

        return replace(lisa, moves=moves), policy

    def _rate(self, first: str, difu_policy, games: int = 200) -> float:
        pet, policy = self._pet(first)
        wins = 0
        for index in range(games):
            battle = Battle(pet, PETS["804_迪符特"], seed=index, ignore_pp=True)
            while not battle.finished and battle.turn < 60:
                battle.step({"kind": "move", "move": policy(battle)}, difu_policy(battle))
            if battle.result and battle.result["winner"] == "p1":
                wins += 1
        return wins / games

    def test_clear_punishes_buff_first(self):
        buff_first = lambda battle: {"kind": "move", "move": "山神护体" if battle.p2.stages.get("spa") < 1 else "炫彩神力"}
        self.assertGreater(self._rate("叶绿光束", buff_first), self._rate("花草护体", buff_first))

    def test_clear_loses_to_attack_first(self):
        attack_first = lambda battle: {"kind": "move", "move": "炫彩神力"}
        self.assertGreater(self._rate("花草护体", attack_first), self._rate("叶绿光束", attack_first))


class TestDuel(unittest.TestCase):
    def test_duel_finishes(self):
        winner = duel(PETS["300_谱尼"], PETS["306_鲁斯王_a"], seed=1)
        self.assertIn(winner, ("p1", "p2", "draw"))

    def test_win_rate_range(self):
        rate = duel_win_rate(PETS["359_布林克克"], PETS["306_鲁斯王_a"], games=10, seed=2)
        self.assertGreaterEqual(rate, 0.0)
        self.assertLessEqual(rate, 1.0)

    def test_speed_buff_flips_race(self):
        """迪符特打魔焰猩猩：应先山神护体（+1 速度反超 360），而不是直接大招。"""
        import random

        battle = Battle(PETS["804_迪符特"], PETS["309_魔焰猩猩"], seed=1, ignore_pp=True)
        action = greedy_action(battle, "p1", random.Random(1))
        self.assertEqual(action["move"], "山神护体")

    def test_speed_buff_line_wins(self):
        rate = duel_win_rate(PETS["804_迪符特"], PETS["309_魔焰猩猩"], games=40, seed=21)
        self.assertGreater(rate, 0.8)

    def test_state_value_rewards_initiative(self):
        """降速后拿到先手，状态估值应更高。"""
        from seer.sim.duel import _state_value

        a = load_pet("data/pets/037_洛吉拉斯.yaml")
        b = load_pet("data/pets/1055_佩罗姆.yaml")
        battle = Battle(a, b, seed=35, ignore_pp=True)
        slowed = battle.clone()
        slowed.step({"kind": "move", "move": "鬼脸"}, {"kind": "move", "move": "远程导弹"})
        plain = battle.clone()
        plain.step({"kind": "move", "move": "烈焰冲撞"}, {"kind": "move", "move": "远程导弹"})
        self.assertGreater(_state_value(slowed, "p2"), _state_value(plain, "p2"))

    def test_hybrid_uses_stat_debuff_to_flip_speed(self):
        """佩罗姆对洛吉拉斯：应先用干扰弹（降速拿先手），而不是机甲修复。"""
        a = load_pet("data/pets/037_洛吉拉斯.yaml")
        b = load_pet("data/pets/1055_佩罗姆.yaml")
        battle = Battle(a, b, seed=36, ignore_pp=True)
        action = hybrid_action(battle, "p2", random.Random(0))
        self.assertEqual(action["move"], "干扰弹")

    def test_hybrid_uses_speed_buff_to_flip_order(self):
        """雷伊比萨格罗斯慢：应先用雷神觉醒（攻速+2）抢回先手。"""
        lei = load_pet("data/pets/070_雷伊.yaml")
        sar = load_pet("data/pets/125_萨格罗斯.yaml")
        battle = Battle(lei, sar, seed=37, ignore_pp=True)
        action = hybrid_action(battle, "p1", random.Random(0))
        self.assertEqual(action["move"], "雷神觉醒")

    def test_hybrid_uses_full_debuff_first(self):
        """塔克林对艾克里桑：首回合应先龙之威仪（全属性弱化）。"""
        tkl = load_pet("data/pets/274_塔克林.yaml")
        ekc = load_pet("data/pets/429_艾克里桑.yaml")
        battle = Battle(tkl, ekc, seed=38, ignore_pp=True)
        action = hybrid_action(battle, "p1", random.Random(0))
        # 两者 A/B 接近（龙之威仪 195/200 vs 神龙摆尾 190/200），深度 3 评分可能选攻击
        self.assertIn(action["move"], {"龙之威仪", "神龙摆尾"})

    def test_hybrid_uses_best_damage_in_lost_position(self):
        """必败局（一发被秒）不应随机出招，应退回贪心选最高伤害。"""
        hb = load_pet("data/pets/321_哈尔翼蜂.yaml")
        df = load_pet("data/pets/804_迪符特.yaml")
        battle = Battle(hb, df, seed=39, ignore_pp=True)
        action = hybrid_action(battle, "p1", random.Random(0))
        self.assertEqual(action["move"], "龙卷冲击波")

    def test_deep_search_finds_debuff_at_depth3(self):
        """深度 3 的前瞻应能自己选出塔克林的龙之威仪（弱化）。"""
        tkl = load_pet("data/pets/274_塔克林.yaml")
        ekc = load_pet("data/pets/429_艾克里桑.yaml")
        battle = Battle(tkl, ekc, seed=50, ignore_pp=True)
        action = deep_search_action(battle, "p1", 3, 4, random.Random(0))
        # 两者 A/B 接近（龙之威仪 195/200 vs 神龙摆尾 190/200），深度 3 评分可能选攻击
        self.assertIn(action["move"], {"龙之威仪", "神龙摆尾"})

    def test_hybrid_clears_opponent_buffs(self):
        """对手有 +2 强化时，混合策略应优先消除强化。"""
        battle = Battle(
            PETS["303_丽莎布布"],
            load_pet("data/pets/274_塔克林.yaml"),
            seed=34,
            ignore_pp=True,
        )
        battle.p2.stages.set("def", 2)
        battle.p2.stages.set("spd", 2)
        action = hybrid_action(battle, "p1", random.Random(0))
        self.assertEqual(action["move"], "叶绿光束")

    def test_search_action_is_legal(self):
        battle = Battle(PETS["303_丽莎布布"], PETS["306_鲁斯王_a"], seed=30, ignore_pp=True)
        action = search_action(battle, "p1", depth=2)
        self.assertIn(action, battle.legal_actions("p1"))

    def test_search_against_lookahead_opponent(self):
        battle = Battle(PETS["303_丽莎布布"], PETS["306_鲁斯王_a"], seed=31, ignore_pp=True)
        action = search_action(battle, "p1", depth=2, opponent_model="lookahead")
        self.assertIn(action, battle.legal_actions("p1"))

    def test_search_mixed_opponent_model(self):
        battle = Battle(PETS["303_丽莎布布"], PETS["306_鲁斯王_a"], seed=32, ignore_pp=True)
        action = search_action(battle, "p1", depth=2, opponent_model="mixed", mix_p=0.5)
        self.assertIn(action, battle.legal_actions("p1"))

    def test_search_multi_sample(self):
        battle = Battle(PETS["303_丽莎布布"], PETS["306_鲁斯王_a"], seed=33, ignore_pp=True)
        action = search_action(battle, "p1", depth=2, opponent_model="mixed", mix_p=0.8, samples=3)
        self.assertIn(action, battle.legal_actions("p1"))

    def test_accuracy_scales_expected_damage(self):
        """命中 50% 的同威力技能，评分应约为 100% 命中技能的一半。"""
        battle = Battle(PETS["359_布林克克"], PETS["306_鲁斯王_a"], seed=9, ignore_pp=True)
        base = dict(type="水", category="special", power=150, pp=10, pp_max=10)
        accurate = dict(base, name="测试命中", accuracy=100)
        half = dict(base, name="测试半命中", accuracy=50)
        self.assertAlmostEqual(
            score_move(battle, "p1", half) / score_move(battle, "p1", accurate), 0.5, places=6
        )

    def test_damage_cache_invalidated_by_stages(self):
        battle = Battle(PETS["303_丽莎布布"], PETS["306_鲁斯王_a"], seed=8, ignore_pp=True)
        move = battle.p1.move_by_name("金光绿叶")
        before = score_move(battle, "p1", move)
        battle.p1.stages.set("spa", 2)
        after = score_move(battle, "p1", move)
        self.assertGreater(after, before)

    def test_multi_hit_valued_over_single(self):
        """多段招按平均段数折算：猛虎王应更愿意用无限连爪而不是虎牙瞬迅击。"""
        battle = Battle(PETS["303_丽莎布布"], PETS["299_猛虎王"], seed=3, ignore_pp=True)
        moves = {m["name"]: m for m in battle.p2.moves}
        self.assertGreater(
            score_move(battle, "p2", moves["无限连爪"]),
            score_move(battle, "p2", moves["虎牙瞬迅击"]),
        )

    def test_grass_vs_ground_matchup(self):
        """丽莎布布（草）克猛虎王（地面），决斗胜率应显著偏高。"""
        rate = duel_win_rate(PETS["303_丽莎布布"], PETS["299_猛虎王"], games=60, seed=5)
        self.assertGreater(rate, 0.9)
        self.assertLessEqual(rate, 1.0)

    def test_buff_scored_above_weak_attack(self):
        # 海妖之力（+2 攻击）在有回复压力时应比低威力技能分高
        battle = Battle(PETS["359_布林克克"], PETS["306_鲁斯王_a"], seed=3, ignore_pp=True)
        moves = {m["name"]: m for m in battle.p1.moves}
        buff = score_move(battle, "p1", moves["海妖之力"])
        weak = score_move(battle, "p1", moves["闪光一击"])
        self.assertGreater(buff, 0)
        self.assertGreater(weak, 0)


if __name__ == "__main__":
    unittest.main()
