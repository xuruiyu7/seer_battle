# -*- coding: utf-8 -*-
"""局面估值 v3：会看“威胁”的估值（2026-11-29，根据用户复盘意见）。

v1 只数双方剩余血量，看不见：对方强化到 +6 后能横扫、灵魂寄托存下的必定致命一击、
消强/弱化技能的价值、该让哪只当炮灰。v3 在血量之外加两项：

1. **在场对拼**：双方在场精灵谁先把对方打倒。伤害按**带能力等级**的数值算（v2 用的是面板，
   所以 +6 攻击和 +0 一样），先后手看先制和带等级的速度，队伍层面存下的必定致命一击算进前几下；
2. **横扫威胁**：对方在场精灵能在单挑里打赢我方几只存活精灵，减去我方在场精灵能打赢对方几只。
   一只开满强化、速度第一的精灵会打赢所有人——这项会变成很大的负分，搜索就会倾向于
   趁它强化时打它、用消强/弱化、把最没用的精灵拿去挡。

权重是手调的（见 docs/mechanics_checklist.md A19），以后由 P5 的估值网络替代。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from seer.engine.damage import expected_move_damage, stab_multiplier
from seer.engine.status import attack_power_multiplier, speed_multiplier
from seer.engine.types import effectiveness

W_MATERIAL, W_RACE, W_THREAT = 0.55, 0.2, 0.25
_DAMAGE_CACHE: Dict[tuple, Tuple[float, int]] = {}


def _usable(pet):
    return [m for m in pet.moves if int(m.get("power") or 0) > 0 and (m.get("pp") is None or int(m["pp"]) > 0)]


def best_hit(attacker, defender) -> Tuple[float, int]:
    """攻击方对防守方最好的一招：(带能力等级的期望伤害, 这招的先制)。"""
    a_st = attacker.stages.values
    d_st = defender.stages.values
    pp_mask = 0
    for i, m in enumerate(attacker.moves):
        pp = m.get("pp")
        if pp is None or pp > 0:
            pp_mask |= 1 << i
    burned = attacker.has_status("burn")
    key = (
        id(attacker.profile), a_st["atk"], a_st["spa"], attacker.stats["atk"], burned,
        id(defender.profile), d_st["def"], d_st["spd"],
        pp_mask,
    )
    cached = _DAMAGE_CACHE.get(key)
    if cached is not None:
        return cached
    best, priority = 0.0, 0
    flat = sum(int(p.get("value", 0)) for p in attacker.passives if p.get("kind") == "attack_flat_damage")
    for move in _usable(attacker):
        move_type = move.get("type")
        type_mult = effectiveness(move_type, defender.profile.types) if move_type not in (None, "", "?") else 1.0
        special = str(move.get("category") or "physical") == "special"
        power = int(move["power"])
        if burned:
            power = max(1, int(power * attack_power_multiplier("burn")))
        atk = attacker.staged("spa") if special else attacker.staged("atk")
        df = defender.staged("spd") if special else defender.staged("def")
        value = expected_move_damage(
            power=power, atk=max(1, atk), df=max(1, df), type_mult=type_mult,
            stab=stab_multiplier(move_type, attacker.profile.types), crit_rate=1 / 16, level=attacker.profile.level,
        ) + flat
        if value > best:
            best, priority = value, int(move.get("priority") or 0)
    if len(_DAMAGE_CACHE) > 200_000:
        _DAMAGE_CACHE.clear()
    _DAMAGE_CACHE[key] = (best, priority)
    return best, priority


_COUNTER_CACHE: Dict[tuple, float] = {}


def counter_multiplier(pet) -> float:
    """在场精灵带着可用的反击技（效果文字解析出 counter）时返回倍数，否则 0。"""
    pp_mask = 0
    for i, m in enumerate(pet.moves):
        pp = m.get("pp")
        if pp is None or pp > 0:
            pp_mask |= 1 << i
    key = (id(pet.profile), pp_mask)
    cached = _COUNTER_CACHE.get(key)
    if cached is not None:
        return cached
    value = _counter_multiplier(pet)
    if len(_COUNTER_CACHE) > 50_000:
        _COUNTER_CACHE.clear()
    _COUNTER_CACHE[key] = value
    return value


def _counter_multiplier(pet) -> float:
    from seer.engine.effects import parse_effect

    for move in pet.moves:
        if move.get("pp") is not None and int(move["pp"]) <= 0:
            continue
        spec = move.get("_spec")
        if spec is None:
            spec = parse_effect(str(move.get("effect") or ""))
        if spec.get("counter"):
            return float(spec["counter"])
    return 0.0


def _hits_needed(damage: float, hp: int, crits: int) -> int:
    if damage <= 0:
        return 99
    if crits <= 0:
        h = math.ceil(hp / damage)
        return h if h < 99 else 99
    hits, left = 0, hp
    while left > 0 and hits < 99:
        left -= damage * (2 if hits < crits else 1)
        hits += 1
    return hits


def race(attacker, defender, attacker_crits: int = 0, defender_crits: int = 0, attacker_first_bonus: float = 0.0) -> float:
    """attacker 对 defender 单挑的胜负倾向 ∈ (-1, 1)：比“几下打倒对方”，平手看谁先出手。"""
    if attacker.fainted:
        return -1.0
    if defender.fainted:
        return 1.0
    dmg_a, pri_a = best_hit(attacker, defender)
    dmg_d, pri_d = best_hit(defender, attacker)
    # 反击技（如鲁斯王【克制】：所受伤害 2 倍反馈）：扛得住一下就等于后手打出 倍数×对方伤害
    for pet, foe_dmg, idx in ((attacker, dmg_d, 0), (defender, dmg_a, 1)):
        mult = counter_multiplier(pet)
        if mult and pet.hp > foe_dmg * (2 if (attacker_crits if idx else defender_crits) else 1):
            counter = mult * foe_dmg
            if idx == 0 and counter > dmg_a:
                dmg_a, pri_a = counter, -6
            elif idx == 1 and counter > dmg_d:
                dmg_d, pri_d = counter, -6
    hits_a = _hits_needed(dmg_a, defender.hp, attacker_crits)
    hits_d = _hits_needed(dmg_d, attacker.hp, defender_crits)
    spe_a = attacker.staged("spe") * speed_multiplier(attacker.status)
    spe_d = defender.staged("spe") * speed_multiplier(defender.status)
    first = 1.0 if (pri_a, spe_a) > (pri_d, spe_d) else (-1.0 if (pri_a, spe_a) < (pri_d, spe_d) else 0.0)
    margin = (hits_d - hits_a) + 0.6 * first + attacker_first_bonus
    return math.tanh(margin / 1.2)


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _active_crits(battle, side: str) -> int:
    pet = battle._side(side)
    return battle.team_crit.get(side, 0) + (0 if pet.fainted else pet.guaranteed_crit)


def threat(battle, side: str) -> float:
    """side 在场精灵能单挑打赢对方存活精灵的比例（0~1）。"""
    me = battle._side(side)
    if me.fainted:
        return 0.0
    other = _other(side)
    crits = _active_crits(battle, side)
    foes = [pet for pet in battle.teams[other] if not pet.fainted]
    if not foes:
        return 1.0
    wins = 0.0
    for foe in foes:
        # 不在场的对手精灵按满等级 0 算（换上来时能力等级清零）
        if foe is battle._side(other):
            score = race(me, foe, crits, _active_crits(battle, other))
        else:
            saved = foe.stages.values
            score = race(me, foe, crits, 0)
            foe.stages.values = saved
        wins += (score + 1) / 2
    return wins / len(foes)


def evaluate_v3(battle, side: str) -> float:
    if battle.finished:
        winner = (battle.result or {}).get("winner")
        return 0.0 if winner == "draw" else (1.0 if winner == side else -1.0)
    other = _other(side)

    def hp(s: str) -> float:
        return sum(p.hp / p.max_hp for p in battle.teams[s] if not p.fainted)

    size = max(len(battle.teams["p1"]), len(battle.teams["p2"]))
    material = (hp(side) - hp(other)) / size
    me, foe = battle._side(side), battle._side(other)
    active = race(me, foe, _active_crits(battle, side), _active_crits(battle, other)) if not (me.fainted or foe.fainted) else 0.0
    sweep = threat(battle, side) - threat(battle, other)
    value = W_MATERIAL * material + W_RACE * active + W_THREAT * sweep
    return max(-0.97, min(0.97, value))


def prune_dominated(values, actions, margin: float = 0.004):
    """去掉被完全压制的行：存在另一行在所有列都不差、且某列明显更好。"""
    import numpy as np

    values = np.asarray(values, dtype=float)
    keep = list(range(len(actions)))
    for i in range(len(actions)):
        for j in range(len(actions)):
            if i == j or j not in keep or i not in keep:
                continue
            if np.all(values[j] >= values[i] - 1e-9) and np.any(values[j] > values[i] + margin):
                keep.remove(i)
                break
    return values[keep], [actions[i] for i in keep], keep


def useless_actions(battle, side: str, actions):
    """去掉**无论对手怎么走都没有收益**的动作，别让搜索去给它们算概率。

    - 满血时用纯回复技（光合作用之类）——回复量为 0，打谁都是 0；
    - 能力等级已经到顶还要继续强化。

    注意不要在这里剔“对免疫属性用状态技”（如寄生种子打草系）：对手换人时种子会种到新
    上场的精灵身上，它的收益取决于对手这一回合的动作，应该交给矩阵博弈去算。
    """
    from seer.engine.effects import parse_effect

    pet = battle._side(side)
    foe = battle._side("p2" if side == "p1" else "p1")
    keep = []
    for action in actions:
        if action.get("kind") != "move":
            keep.append(action)
            continue
        move = pet.move_by_name(action["move"]) or {}
        spec = move.get("_spec") or parse_effect(str(move.get("effect") or ""))
        power = int(move.get("power") or 0)

        if power == 0 and spec.get("heal_fraction") and pet.hp >= pet.max_hp:
            continue
        changes = spec.get("stat") or []
        if power == 0 and changes:
            capped = True
            for change in changes:
                delta = int(change.get("delta", 0))
                stat = change.get("stat")
                if change.get("target") == "self" and delta > 0:
                    capped = capped and pet.stages.get(stat) >= 6
                elif change.get("target") == "opponent" and delta < 0:
                    capped = capped and foe.stages.get(stat) <= -6
                else:
                    capped = False
            if capped:
                continue
        keep.append(action)
    return keep or actions


__all__ = ["evaluate_v3", "race", "threat", "best_hit", "prune_dominated", "useless_actions"]
