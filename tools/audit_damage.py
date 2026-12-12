#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""伤害保真度审计：对照 reference/damage_model.py 的官方公式。

用法：
    python tools/audit_damage.py --samples 200
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference"))

from damage_model import ROLLS, damage_for_roll  # noqa: E402
from seer.engine.combatant import Combatant  # noqa: E402
from seer.engine.damage import move_damage  # noqa: E402
from seer.engine.pet import load_pet  # noqa: E402
from seer.engine.types import effectiveness  # noqa: E402
from seer.engine.damage import stab_multiplier  # noqa: E402

CRIT_RATE = 1 / 16


def _as_combatant(pet):
    return pet if hasattr(pet, "profile") else Combatant.from_pet(pet)


def expected_distribution(level, power, atk, df, type_mult, stab, crit_rate=CRIT_RATE):
    """按官方公式构造 {伤害: 概率}，会心按 crit_rate 分摊。"""
    hits = {}
    for crit, prob in ((1, 1 - crit_rate), (2, crit_rate)):
        for roll in ROLLS:
            damage = damage_for_roll(
                level=level,
                power=power,
                atk=atk,
                df=df,
                roll=roll,
                type_mult=type_mult,
                stab=stab,
                crit_mult=crit,
            )
            hits[damage] = hits.get(damage, 0.0) + prob / len(ROLLS)
    return hits


def same_distribution(actual, expect, tol: float = 1e-9) -> bool:
    if set(actual) != set(expect):
        return False
    return all(abs(float(actual[k]) - expect[k]) <= tol for k in expect)


def compare_once(attacker, defender, move, rng):
    attacker = _as_combatant(attacker)
    defender = _as_combatant(defender)
    power = int(move.get("power") or 0)
    if power <= 0:
        return None
    move_type = move.get("type")
    type_mult = (
        effectiveness(move_type, defender.profile.types)
        if move_type not in (None, "", "?")
        else 1.0
    )
    special = str(move.get("category") or "physical") == "special"
    atk = attacker.stats["spa"] if special else attacker.stats["atk"]
    df = defender.stats["spd"] if special else defender.stats["def"]
    stab = stab_multiplier(move_type, attacker.profile.types)
    actual = move_damage(
        power=power, atk=atk, df=df, type_mult=type_mult, stab=stab,
        level=attacker.profile.level,
    )
    expect = expected_distribution(attacker.profile.level, power, atk, df, type_mult, stab)
    return move["name"], actual, expect


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(description="伤害公式保真度审计")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    pets = [load_pet(path) for path in sorted((ROOT / "data" / "pets").glob("*.yaml"))]
    rng = random.Random(args.seed)
    checked = 0
    mismatches = []
    for _ in range(args.samples):
        attacker = rng.choice(pets)
        defender = rng.choice(pets)
        if not attacker.moves:
            continue
        move = rng.choice(attacker.moves)
        result = compare_once(attacker, defender, move, rng)
        if result is None:
            continue
        name, actual, expect = result
        checked += 1
        if not same_distribution(actual, expect):
            mismatches.append((attacker.name, defender.name, name, actual, expect))
    print(f"checked={checked} mismatches={len(mismatches)}")
    for row in mismatches[:5]:
        print("  MISMATCH", row[0], "->", row[1], row[2])
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
