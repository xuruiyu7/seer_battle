# -*- coding: utf-8 -*-
"""特征 v4 = v2（56 维）+ 关键战术状态（66 维）= 122 维。

解决 v2（56 维）交叉熵卡在 ~0.50 的信息盲区：
1. 精确异常细分（每方 7 维）：睡眠 / 其余控制 / 烧伤（降物攻）/ 中毒 / 寄生（吸血压制）/ 冻伤 / 剩余回合；
2. 回合类效果与队伍继承（每方 12 维）：保护、虚无、必暴、持续回血、增伤、物/特减伤、闪避特攻、
   伤害上限、持续固伤、免弱化、下一只出战加成/削血；
3. 在场技能组战术能力（每方 9 维）：先制技对对方当前血量的斩杀比、消强、强化、回复、控场、
   固伤/比例削血、最佳攻击技剩余 PP、对对方最高属性倍率、面板速度档；
4. 替补与全队战术纵深（每方 5 维）：健康替补比例、替补最高速差（复仇杀）、替补最高先制斩杀比、
   在场精灵超速对方存活队的比例（推队潜力）、在场精灵对对方替补的平均压制伤害。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from seer.arena.evaluation import best_hit
from seer.engine.damage import expected_move_damage, stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.status import attack_power_multiplier, is_control, speed_multiplier
from seer.engine.types import effectiveness
from seer.learn.features2 import features_list as features_v2_list

_KIT_CACHE: Dict[tuple, Tuple[float, float, float, float, float]] = {}
_PRIO_CACHE: Dict[tuple, Tuple[float, float, float]] = {}


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _pp_mask(pet) -> int:
    mask = 0
    for i, m in enumerate(pet.moves):
        pp = m.get("pp")
        if pp is None or pp > 0:
            mask |= 1 << i
    return mask


def _kit_flags(pet) -> Tuple[float, float, float, float, float]:
    """(has_clear, has_setup, has_heal, has_control, has_fixed_or_cut)。按 (profile, pp_mask) 缓存。"""
    key = (id(pet.profile), _pp_mask(pet))
    cached = _KIT_CACHE.get(key)
    if cached is not None:
        return cached
    has_clear = has_setup = has_heal = has_control = has_fixed = 0.0
    for m in pet.moves:
        pp = m.get("pp")
        if pp is not None and pp <= 0:
            continue
        spec = m.get("_spec")
        if spec is None:
            spec = parse_effect(str(m.get("effect") or ""))
            m["_spec"] = spec
        if spec.get("clear_opponent_stages") or spec.get("clear_stages") or spec.get("steal_stages"):
            has_clear = 1.0
        if any(c.get("target") == "self" and int(c.get("delta", 0)) > 0 for c in spec.get("stat") or ()):
            has_setup = 1.0
        if spec.get("heal_fraction") or spec.get("heal_flat") or spec.get("regen") or spec.get("drain_fraction"):
            has_heal = 1.0
        st = spec.get("status")
        if st:
            try:
                from seer.engine.status import normalize_status

                if is_control(normalize_status(st["name"])):
                    has_control = 1.0
            except KeyError:
                pass
        if (
            spec.get("fixed_damage")
            or spec.get("max_hp_fraction_damage")
            or spec.get("sacrifice_damage")
            or spec.get("dot")
            or spec.get("flat_bonus_turns")
        ):
            has_fixed = 1.0
    if len(_KIT_CACHE) > 50_000:
        _KIT_CACHE.clear()
    res = (has_clear, has_setup, has_heal, has_control, has_fixed)
    _KIT_CACHE[key] = res
    return res


def _priority_and_eff(attacker, defender) -> Tuple[float, float, float]:
    """(最高先制期望伤害, 最高属性克制倍率, 最佳攻击技 PP 比例)。"""
    a_st = attacker.stages.values
    d_st = defender.stages.values
    mask = _pp_mask(attacker)
    burned = attacker.has_status("burn")
    key = (
        id(attacker.profile), a_st["atk"], a_st["spa"], attacker.stats["atk"], burned,
        id(defender.profile), d_st["def"], d_st["spd"],
        mask,
    )
    cached = _PRIO_CACHE.get(key)
    if cached is not None:
        return cached
    best_prio = 0.0
    max_eff = 0.0
    best_dmg = -1.0
    best_pp_ratio = 0.0
    flat = sum(int(p.get("value", 0)) for p in attacker.passives if p.get("kind") == "attack_flat_damage")
    for m in attacker.moves:
        pp = m.get("pp")
        if pp is not None and pp <= 0:
            continue
        power = int(m.get("power") or 0)
        if power <= 0:
            continue
        mtype = m.get("type")
        type_mult = effectiveness(mtype, defender.profile.types) if mtype not in (None, "", "?") else 1.0
        if type_mult > max_eff:
            max_eff = type_mult
        special = str(m.get("category") or "physical") == "special"
        p = max(1, int(power * attack_power_multiplier("burn"))) if burned else power
        atk = attacker.staged("spa") if special else attacker.staged("atk")
        df = defender.staged("spd") if special else defender.staged("def")
        dmg = expected_move_damage(
            power=p, atk=max(1, atk), df=max(1, df), type_mult=type_mult,
            stab=stab_multiplier(mtype, attacker.profile.types), crit_rate=1 / 16, level=attacker.profile.level,
        )
        if dmg > 0 and flat:
            dmg += flat
        if dmg > best_dmg:
            best_dmg = dmg
            pp_max = m.get("pp_max") or pp or 1
            best_pp_ratio = (float(pp) / float(pp_max)) if pp is not None else 1.0
        if int(m.get("priority") or 0) > 0 and dmg > best_prio:
            best_prio = dmg
    if len(_PRIO_CACHE) > 200_000:
        _PRIO_CACHE.clear()
    res = (best_prio, max_eff, best_pp_ratio)
    _PRIO_CACHE[key] = res
    return res


def _side_tactical(battle, side: str) -> List[float]:
    other = _other(side)
    me = battle._side(side)
    foe = battle._side(other)
    team = battle.teams[side]
    foe_team = battle.teams[other]

    # 1. 精确异常细分（7 维，支持多异常叠加）
    sts = me.active_statuses() if not me.fainted else {}
    is_sleep = 1.0 if "sleep" in sts else 0.0
    is_other_ctrl = 1.0 if any(s in sts for s in ("paralysis", "afraid", "fatigue", "petrify")) else 0.0
    is_burn = 1.0 if "burn" in sts else 0.0
    is_poison = 1.0 if "poison" in sts else 0.0
    is_leech = 1.0 if "leech" in sts else 0.0
    is_frost = 1.0 if "frostbite" in sts else 0.0
    st_turns = min(3, max((int(t) for t in sts.values()), default=0)) / 3.0 if sts else 0.0
    block: List[float] = [is_sleep, is_other_ctrl, is_burn, is_poison, is_leech, is_frost, st_turns]

    # 2. 回合类效果与队伍继承（12 维）
    mods = me.mods if not me.fainted else {}
    out_mult = float(mods["damage_out_mult"][0]) - 1.0 if "damage_out_mult" in mods else 0.0
    if out_mult > 1.5:
        out_mult = 1.5
    elif out_mult < -1.0:
        out_mult = -1.0
    in_phys = 1.0 - float(mods["damage_in_physical"][0]) if "damage_in_physical" in mods else 0.0
    in_spec = 1.0 - float(mods["damage_in_special"][0]) if "damage_in_special" in mods else 0.0
    next_bonus = 1.0 if (battle.next_pet_stages.get(side) or battle.next_pet_hp_cut.get(other, 0.0) > 0) else 0.0
    block += [
        min(2, me.protect_turns) / 2.0 if not me.fainted else 0.0,
        min(2, int(mods.get("void_turns", 0))) / 2.0,
        min(2, me.guaranteed_crit) / 2.0 if not me.fainted else 0.0,
        min(3, me.regen_turns) / 3.0 if not me.fainted else 0.0,
        out_mult,
        in_phys,
        in_spec,
        1.0 if "evade_special" in mods else 0.0,
        1.0 if "damage_cap" in mods else 0.0,
        1.0 if "dot" in mods else 0.0,
        1.0 if mods.get("immune_stat_drop") else 0.0,
        next_bonus,
    ]

    # 3. 在场技能组战术能力（9 维）
    if me.fainted or foe.fainted:
        block += [0.0] * 9
    else:
        prio_dmg, max_eff, best_pp = _priority_and_eff(me, foe)
        prio_ratio = prio_dmg / max(1, foe.hp)
        if prio_ratio > 2.0:
            prio_ratio = 2.0
        has_clear, has_setup, has_heal, has_ctrl, has_fixed = _kit_flags(me)
        block += [
            prio_ratio,
            has_clear,
            has_setup,
            has_heal,
            has_ctrl,
            has_fixed,
            best_pp,
            min(4.0, max_eff) / 4.0,
            min(1.5, me.stats.get("spe", 0) / 400.0),
        ]

    # 4. 替补与全队战术纵深（5 维）
    active_idx = battle.active[side]
    bench = [p for i, p in enumerate(team) if not p.fainted and i != active_idx]
    healthy_bench = sum(1 for p in bench if p.hp * 2 >= p.max_hp) / 5.0
    if bench and not foe.fainted:
        foe_spe = foe.staged("spe") * speed_multiplier(foe.status)
        max_b_spe = max(p.stats.get("spe", 0) for p in bench)
        spe_diff = (max_b_spe - foe_spe) / 300.0
        if spe_diff > 2.0:
            spe_diff = 2.0
        elif spe_diff < -2.0:
            spe_diff = -2.0
        max_b_prio = max(_priority_and_eff(p, foe)[0] for p in bench) / max(1, foe.hp)
        if max_b_prio > 2.0:
            max_b_prio = 2.0
    else:
        spe_diff = 0.0
        max_b_prio = 0.0

    foe_alive = [p for p in foe_team if not p.fainted]
    if not me.fainted and foe_alive:
        me_spe = me.staged("spe") * speed_multiplier(me.status)
        foe_active_idx = battle.active[other]
        outspeed = 0
        hit_sum = 0.0
        for idx, fp in enumerate(foe_team):
            if fp.fainted:
                continue
            fp_spe = (fp.staged("spe") * speed_multiplier(fp.status)) if idx == foe_active_idx else fp.stats.get("spe", 0)
            if me_spe > fp_spe:
                outspeed += 1
            dmg, _ = best_hit(me, fp)
            r = dmg / max(1, fp.max_hp)
            hit_sum += 1.5 if r > 1.5 else r
        outspeed_frac = outspeed / len(foe_alive)
        hit_mean = hit_sum / len(foe_alive)
    else:
        outspeed_frac = 0.0
        hit_mean = 0.0

    block += [healthy_bench, spe_diff, max_b_prio, outspeed_frac, hit_mean]
    return block


def features_list(battle, side: str) -> List[float]:
    other = _other(side)
    return features_v2_list(battle, side) + _side_tactical(battle, side) + _side_tactical(battle, other)


def features(battle, side: str) -> np.ndarray:
    return np.asarray(features_list(battle, side), dtype=np.float32)


def feature_size() -> int:
    return 56 + 33 * 2


__all__ = ["features", "features_list", "feature_size"]
