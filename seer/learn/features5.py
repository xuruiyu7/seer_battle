# -*- coding: utf-8 -*-
"""特征 v5 = v2（56 维）+ 双方增强战术特征（2 × 39 = 78 维）= 134 维；
特征 v5p = v5（134 维）+ 增强 4 技能槽（40 维）+ 增强 5 替补槽（15 维）= 189 维。

相比 v4 / v4p（122 / 177 维）的核心改进：
1. 修复“对手刚倒下待替补（foe.fainted）”时把在场技能战术/先制/技能槽克制全清零的盲区，
   改按对手剩余存活全队聚合，让价值头与策略头在待替补叶子不再闭眼打分；
2. 新增 6 维/方强推队与止推特征：
   - 同时超速且一招斩杀（含必暴加成）的敌方存活比例；
   - 先制技即可斩杀的敌方存活比例；
   - 我方在具推队能力（可秒过半对手）时保有的血量比例；
   - 敌方“能挡住推队”的止推点比例（速度更快 / 吃得下一击 / 带先手消强或先手异常）；
   - 在场进攻核心净强化档（max(攻, 特攻)/6 + 0.5×速/6）；
   - 是否处于本方待替补/首发选择阶段。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from seer.arena.evaluation import best_hit, race
from seer.engine.damage import stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.status import is_control, speed_multiplier
from seer.engine.types import effectiveness
from seer.learn.features2 import features_list as features_v2_list
from seer.learn.features3 import BENCH_FEATURES, BENCH_SLOTS, MOVE_FEATURES, MOVE_SLOTS, _move_flags
from seer.learn.features4 import _kit_flags, _pp_mask, _priority_and_eff

_PRIO_DISRUPT_CACHE: Dict[tuple, Tuple[bool, bool]] = {}


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _prio_disrupt_flags(pet) -> Tuple[bool, bool]:
    """(是否有可用先手消强/偷强技, 是否有可用先手异常技)。按 (profile, pp_mask) 缓存。"""
    key = (id(pet.profile), _pp_mask(pet))
    cached = _PRIO_DISRUPT_CACHE.get(key)
    if cached is not None:
        return cached
    has_prio_clear = False
    has_prio_status = False
    for m in pet.moves:
        pp = m.get("pp")
        if pp is not None and pp <= 0:
            continue
        if int(m.get("priority") or 0) <= 0:
            continue
        spec = m.get("_spec")
        if spec is None:
            spec = parse_effect(str(m.get("effect") or ""))
            m["_spec"] = spec
        if spec.get("clear_opponent_stages") or spec.get("clear_stages") or spec.get("steal_stages"):
            has_prio_clear = True
        if spec.get("status"):
            has_prio_status = True
    if len(_PRIO_DISRUPT_CACHE) > 50_000:
        _PRIO_DISRUPT_CACHE.clear()
    res = (has_prio_clear, has_prio_status)
    _PRIO_DISRUPT_CACHE[key] = res
    return res


def _side_tactical_v5(battle, side: str) -> List[float]:
    other = _other(side)
    me = battle._side(side)
    foe = battle._side(other)
    team = battle.teams[side]
    foe_team = battle.teams[other]
    foe_alive = [p for p in foe_team if not p.fainted]

    # 1. 精确异常细分（7 维）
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
    out_mult = max(-1.0, min(1.5, out_mult))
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

    # 3. 在场技能组战术能力（9 维，修复 foe.fainted 清零盲区）
    if me.fainted:
        block += [0.0] * 9
    else:
        has_clear, has_setup, has_heal, has_ctrl, has_fixed = _kit_flags(me)
        spe_norm = min(1.5, me.stats.get("spe", 0) / 400.0)
        if not foe.fainted:
            prio_dmg, max_eff, best_pp = _priority_and_eff(me, foe)
            prio_ratio = min(2.0, prio_dmg / max(1, foe.hp))
            max_eff_norm = min(4.0, max_eff) / 4.0
        elif foe_alive:
            prio_sum = eff_sum = pp_sum = 0.0
            for fp in foe_alive:
                pd, mef, bpp = _priority_and_eff(me, fp)
                prio_sum += min(2.0, pd / max(1, fp.hp))
                eff_sum += min(4.0, mef) / 4.0
                pp_sum += bpp
            n_fa = len(foe_alive)
            prio_ratio = prio_sum / n_fa
            max_eff_norm = eff_sum / n_fa
            best_pp = pp_sum / n_fa
        else:
            prio_ratio = max_eff_norm = best_pp = 0.0
        block += [
            prio_ratio,
            has_clear,
            has_setup,
            has_heal,
            has_ctrl,
            has_fixed,
            best_pp,
            max_eff_norm,
            spe_norm,
        ]

    # 4. 替补与全队战术纵深（5 维） + 5. 强推队/止推感知（6 维）
    active_idx = battle.active[side]
    bench = [p for i, p in enumerate(team) if not p.fainted and i != active_idx]
    healthy_bench = sum(1 for p in bench if p.hp * 2 >= p.max_hp) / 5.0
    if bench and not foe.fainted:
        foe_spe = foe.staged("spe") * speed_multiplier(foe.status)
        max_b_spe = max(p.stats.get("spe", 0) for p in bench)
        spe_diff = max(-2.0, min(2.0, (max_b_spe - foe_spe) / 300.0))
        max_b_prio = min(2.0, max(_priority_and_eff(p, foe)[0] for p in bench) / max(1, foe.hp))
    elif bench and foe_alive:
        foe_spe = max(p.stats.get("spe", 0) for p in foe_alive)
        max_b_spe = max(p.stats.get("spe", 0) for p in bench)
        spe_diff = max(-2.0, min(2.0, (max_b_spe - foe_spe) / 300.0))
        max_b_prio = min(
            2.0,
            sum(max(_priority_and_eff(p, fp)[0] for p in bench) / max(1, fp.hp) for fp in foe_alive) / len(foe_alive),
        )
    else:
        spe_diff = 0.0
        max_b_prio = 0.0

    if not me.fainted and foe_alive:
        me_spe = me.staged("spe") * speed_multiplier(me.status)
        foe_active_idx = battle.active[other]
        crit_boost = 1.8 if me.guaranteed_crit > 0 else 1.0
        outspeed = 0
        hit_sum = 0.0
        sweep_ohko = 0
        sweep_prio_ohko = 0
        foe_stoppers = 0
        for idx, fp in enumerate(foe_team):
            if fp.fainted:
                continue
            fp_spe = (fp.staged("spe") * speed_multiplier(fp.status)) if idx == foe_active_idx else fp.stats.get("spe", 0)
            faster = me_spe > fp_spe
            if faster:
                outspeed += 1
            dmg, _ = best_hit(me, fp)
            r = dmg / max(1, fp.max_hp)
            hit_sum += 1.5 if r > 1.5 else r
            ohko = (dmg * crit_boost) >= fp.hp * 0.95
            if faster and ohko:
                sweep_ohko += 1
            prio_d = _priority_and_eff(me, fp)[0] * crit_boost
            if prio_d >= fp.hp * 0.95:
                sweep_prio_ohko += 1
            p_clear, p_status = _prio_disrupt_flags(fp)
            if (not faster) or (not ohko) or p_clear or p_status:
                foe_stoppers += 1
        n_fa = len(foe_alive)
        outspeed_frac = outspeed / n_fa
        hit_mean = hit_sum / n_fa
        sweep_ohko_frac = sweep_ohko / n_fa
        sweep_prio_ohko_frac = sweep_prio_ohko / n_fa
        sweep_hp_ratio = (me.hp / max(1, me.max_hp)) if sweep_ohko_frac >= 0.5 else 0.0
        foe_stoppers_frac = foe_stoppers / n_fa
        net_stage_off = max(
            -1.5,
            min(1.5, max(me.stages.get("atk"), me.stages.get("spa")) / 6.0 + 0.5 * me.stages.get("spe") / 6.0),
        )
    else:
        outspeed_frac = 0.0
        hit_mean = 0.0
        sweep_ohko_frac = 0.0
        sweep_prio_ohko_frac = 0.0
        sweep_hp_ratio = 0.0
        foe_stoppers_frac = 0.0
        net_stage_off = 0.0

    is_pending = 1.0 if battle.pending.get(side) else 0.0
    block += [
        healthy_bench,
        spe_diff,
        max_b_prio,
        outspeed_frac,
        hit_mean,
        sweep_ohko_frac,
        sweep_prio_ohko_frac,
        sweep_hp_ratio,
        foe_stoppers_frac,
        net_stage_off,
        is_pending,
    ]
    return block


def _move_block_v5(pet, foe, foe_alive) -> List[float]:
    block: List[float] = []
    foe_types = tuple(foe.profile.types) if not foe.fainted else ()
    for i in range(MOVE_SLOTS):
        if i >= len(pet.moves):
            block += [0.0] * MOVE_FEATURES
            continue
        move = pet.moves[i]
        power = int(move.get("power") or 0)
        category = str(move.get("category") or "")
        pp = move.get("pp")
        pp_max = move.get("pp_max") or pp or 1
        pp_ratio = (float(pp) / float(pp_max)) if pp is not None else 1.0
        acc = float(move.get("accuracy") or 100) / 100.0
        prio = float(move.get("priority") or 0) / 3.0
        mtype = str(move.get("type") or "")
        if foe_types and mtype not in ("", "?"):
            eff = float(effectiveness(mtype, foe_types)) / 4.0
            stab = 1.0 if stab_multiplier(mtype, pet.profile.types) > 1.0 else 0.0
        elif foe_alive and mtype not in ("", "?"):
            eff = sum(float(effectiveness(mtype, fp.profile.types)) for fp in foe_alive) / (4.0 * len(foe_alive))
            stab = 1.0 if stab_multiplier(mtype, pet.profile.types) > 1.0 else 0.0
        else:
            eff, stab = 1.0 / 4.0, (1.0 if stab_multiplier(mtype, pet.profile.types) > 1.0 else 0.0)
        is_setup, is_heal = _move_flags(move)
        block += [
            pp_ratio,
            min(1.0, power / 150.0),
            1.0 if category == "physical" else 0.0,
            1.0 if category == "special" else 0.0,
            acc,
            prio,
            eff,
            stab,
            is_setup,
            is_heal,
        ]
    return block


def _bench_block_v5(battle, side: str, foe) -> List[float]:
    team = battle.teams[side]
    active = battle.active[side]
    block: List[float] = []
    slots = 0
    for index, pet in enumerate(team):
        if index == active:
            continue
        race_val = float(race(pet, foe)) if not pet.fainted and not foe.fainted else (0.0 if not pet.fainted else -1.0)
        block += [
            pet.hp / pet.max_hp if not pet.fainted else 0.0,
            race_val,
            0.0 if pet.fainted else 1.0,
        ]
        slots += 1
        if slots == BENCH_SLOTS:
            break
    block += [0.0] * (BENCH_SLOTS - slots) * BENCH_FEATURES
    return block


def features_list(battle, side: str) -> List[float]:
    other = _other(side)
    return features_v2_list(battle, side) + _side_tactical_v5(battle, side) + _side_tactical_v5(battle, other)


def features(battle, side: str) -> np.ndarray:
    return np.asarray(features_list(battle, side), dtype=np.float32)


def features_v5p_list(battle, side: str) -> List[float]:
    other = _other(side)
    me, foe = battle._side(side), battle._side(other)
    foe_alive = [p for p in battle.teams[other] if not p.fainted]
    return (
        features_list(battle, side)
        + _move_block_v5(me, foe, foe_alive)
        + _bench_block_v5(battle, side, foe)
    )


def features_v5p(battle, side: str) -> np.ndarray:
    return np.asarray(features_v5p_list(battle, side), dtype=np.float32)


def feature_size() -> int:
    return 56 + 39 * 2


def feature_size_v5p() -> int:
    return feature_size() + MOVE_SLOTS * MOVE_FEATURES + BENCH_SLOTS * BENCH_FEATURES


__all__ = [
    "features",
    "features_list",
    "features_v5p",
    "features_v5p_list",
    "feature_size",
    "feature_size_v5p",
]
