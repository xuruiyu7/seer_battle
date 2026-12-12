# -*- coding: utf-8 -*-
import random
import unittest

from seer.engine.pet import load_pet
from seer.sim.battle import Battle


def damage_of(attacker_path, defender_path, move_name, effect, *, defender_move=None, defender_stage=None, seed=0):
    attacker = load_pet(attacker_path)
    defender = load_pet(defender_path)
    for move in attacker.moves:
        if move["name"] == move_name:
            move["effect"] = effect
            move["_spec"] = None
    battle = Battle([attacker], [defender], seed=seed, ignore_pp=True)
    if defender_stage:
        battle.p2.stages.set(defender_stage[0], defender_stage[1])
    reply = defender_move or defender.moves[0]["name"]
    events = battle.step({"kind": "move", "move": move_name}, {"kind": "move", "move": reply})
    hits = [event for event in events if event.get("type") == "move" and event.get("user") == "p1"]
    return hits[0] if hits else {}


class TestDamageModifiers(unittest.TestCase):
    def test_pierce_boost(self):
        base = damage_of("data/pets/804_迪符特.yaml", "data/pets/303_丽莎布布.yaml", "炫彩神力", "", defender_stage=("spd", 2))
        pierced = damage_of(
            "data/pets/804_迪符特.yaml", "data/pets/303_丽莎布布.yaml", "炫彩神力", "无视对手能力提升状态", defender_stage=("spd", 2)
        )
        self.assertGreater(pierced["damage"], base["damage"])

    def test_ignore_defense(self):
        base = damage_of("data/pets/804_迪符特.yaml", "data/pets/303_丽莎布布.yaml", "炫彩神力", "")
        ignored = damage_of("data/pets/804_迪符特.yaml", "data/pets/303_丽莎布布.yaml", "炫彩神力", "忽略对手防御值和特防值的50%")
        self.assertGreater(ignored["damage"], base["damage"])

    def test_no_weakness(self):
        base = damage_of("data/pets/760_炎魔.yaml", "data/pets/729_鱼龙王.yaml", "苍炎日无极", "", defender_move="祈雨")
        fixed = damage_of("data/pets/760_炎魔.yaml", "data/pets/729_鱼龙王.yaml", "苍炎日无极", "不会出现微弱", defender_move="祈雨")
        self.assertLess(base["type_mult"], 1.0)
        self.assertEqual(fixed["type_mult"], 1.0)
        self.assertGreater(fixed["damage"], base["damage"])


if __name__ == "__main__":
    unittest.main()
