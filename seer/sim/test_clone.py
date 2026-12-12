# -*- coding: utf-8 -*-
"""Battle.clone() 必须与完全深拷贝行为一致，且与原局面互不影响。"""

from __future__ import annotations

import json
import random
import unittest

from seer.sim.battle import Battle
from seer.sim.selfplay import random_action
from seer.sim.teams import load_teams


def _snapshot(battle: Battle) -> str:
    """覆盖所有会变的状态（含 mods/场地/rng），用于比对。"""
    sides = {}
    for side, team in battle.teams.items():
        sides[side] = [
            {
                "hp": pet.hp,
                "status": pet.status,
                "status_turns": pet.status_turns,
                "stages": pet.stages.as_dict(),
                "stats": pet.stats,
                "pp": [move.get("pp") for move in pet.moves],
                "mods": {key: repr(value) for key, value in pet.mods.items()},
                "counters": [pet.protect_turns, pet.guaranteed_crit, pet.regen_turns, pet.regen_fraction],
            }
            for pet in team
        ]
    return json.dumps(
        {
            "sides": sides,
            "active": battle.active,
            "turn": battle.turn,
            "fields": repr(battle.fields),
            "result": battle.result,
            "rng": battle.rng.random(),  # 读一个数代表 rng 状态（随后复原）
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _safe_snapshot(battle: Battle) -> str:
    state = battle.rng.getstate()
    try:
        return _snapshot(battle)
    finally:
        battle.rng.setstate(state)


class CloneTest(unittest.TestCase):
    def setUp(self):
        teams = load_teams()
        names = sorted(teams)
        self.pairs = [(teams[a].members, teams[b].members) for a, b in zip(names, names[1:] + names[:1])]

    def _midgame(self, p1, p2, seed: int, turns: int) -> Battle:
        battle = Battle(p1, p2, seed=seed)
        rng = random.Random(seed)
        for _ in range(turns):
            if battle.finished:
                break
            battle.step(random_action(battle, "p1", rng), random_action(battle, "p2", rng))
        return battle

    def test_clone_matches_deepcopy_and_is_independent(self):
        checked = 0
        for pair_index, (p1, p2) in enumerate(self.pairs):
            for seed in range(6):
                battle = self._midgame(p1, p2, seed=pair_index * 100 + seed, turns=seed * 3)
                if battle.finished:
                    continue
                before = _safe_snapshot(battle)
                fast, deep = battle.clone(), battle.deep_clone()
                self.assertEqual(_safe_snapshot(fast), before)
                rng_fast, rng_deep = random.Random(seed), random.Random(seed)
                for _ in range(60):
                    if fast.finished:
                        break
                    a1, a2 = random_action(fast, "p1", rng_fast), random_action(fast, "p2", rng_fast)
                    b1, b2 = random_action(deep, "p1", rng_deep), random_action(deep, "p2", rng_deep)
                    self.assertEqual((a1, a2), (b1, b2))
                    fast.step(a1, a2)
                    deep.step(b1, b2)
                    self.assertEqual(_safe_snapshot(fast), _safe_snapshot(deep))
                # 原局面没有被克隆体的推进污染
                self.assertEqual(_safe_snapshot(battle), before)
                checked += 1
        self.assertGreater(checked, 20)

    def test_passive_use_counters_not_shared(self):
        """迷你果免疫（uses 原地递减）在克制体里用掉，不能影响原局面。"""
        from seer.engine.buffs import load_buffs
        from seer.engine.combatant import Combatant
        from seer.engine.paths import ROOT
        from seer.engine.pet import load_pet

        rules = load_buffs(ROOT / "data" / "custom_buffs.json")
        attacker = Combatant.from_pet(load_pet(ROOT / "data" / "pets" / "300_谱尼.yaml"))
        holder = Combatant.from_pet(load_pet(ROOT / "data" / "pets" / "303_丽莎布布.yaml"), rules[295])
        battle = Battle(attacker, holder, seed=0)
        other_type = next(t for t in ("火", "水", "草", "电") if t not in battle.p2.profile.types)
        clone = battle.clone()
        self.assertEqual(clone._apply_immunity(clone.p2, other_type, 100), 0)  # 克制体用掉免疫
        self.assertEqual(clone._apply_immunity(clone.p2, other_type, 100), 100)
        self.assertEqual(battle._apply_immunity(battle.p2, other_type, 100), 0)  # 原局面仍有免疫


if __name__ == "__main__":
    unittest.main()
