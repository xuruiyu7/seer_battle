# -*- coding: utf-8 -*-
"""特征 v6e = v5p（189 维全局/在场特征）+ 12 只精灵 × 14 维动态角色定位矩阵（168 维）= 357 维。

解决前代特征“看不见后排精灵定位、保核心、联防点与最后一只兜底消强”的盲区：
- 己方 6 只（[在场, 替补0..4]）与敌方 6 只（[在场, 替补0..4]），每只计算 14 维实时角色向量：
  0.  hp_ratio              当前血量比例（倒下或空位=0，兼作存活掩码）
  1.  key_pp_ratio          关键技能（高威力/先手/消强/保护/继承/强化/控场）剩余 PP 比例
  2.  is_active             是否在场
  3.  lead_stability        稳健首发/换血（无弱点抗压 + 坦度 + 无强化 1v1 均胜，如泰勒斯）
  4.  anchor_stay_in        留场压制（先手消强 / 强弱化 / 高速保护虚无闪避）
  5.  anti_sweep_clear      兜底消强（仅当对手仍有强化手时激活，先手消强 > 坦度消强 > 脆皮消强）
  6.  setup_sweeper         核心主C/强化推队潜质（带强化 + 强化后超速斩杀倾向）
  7.  defensive_pivot       联防承伤手（抗对方最高威胁主C + 坦度 + 回复）
  8.  duelist_1v1           单挑对拼手（裸上场 1v1 平均胜率 + 反击/比例扣血换子）
  9.  revenge_cleaner       高速收割（速度压制 + 先制对残血敌人的斩杀能力）
  10. disruptor_status      控场/异常干扰（高速控制 + 烧伤/寄生/中毒耗血逼换）
  11. team_enabler          自爆/团队继承铺垫（灵魂寄托/献身大海等且后排有队友可吃加成）
  12. core_irreplaceability 主C不可替代性（去掉它后我方全队覆盖胜率会暴跌多少）
  13. unique_role_scarcity  功能唯一性（最后一只可消强/最后一只抗主C联防盾的稀缺警告）
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from seer.engine.effects import parse_effect
from seer.engine.status import is_control, normalize_status, speed_multiplier
from seer.engine.types import effectiveness
import seer.learn.features2 as _f2
from seer.learn.features4 import _pp_mask, _priority_and_eff
from seer.learn.features5 import features_v5p_list

GLOBAL_DIM = 189
TEAM_SLOTS = 6
ENTITY_DIM = 14

_ROLE_KIT_CACHE: Dict[tuple, Tuple[float, ...]] = {}
_TYPE_ATK_CACHE: Dict[tuple, float] = {}


def _other(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _worst_type_eff(atk_types: Tuple[str, ...], def_types: Tuple[str, ...]) -> float:
    key = (atk_types, def_types)
    cached = _TYPE_ATK_CACHE.get(key)
    if cached is not None:
        return cached
    val = max((float(effectiveness(t, def_types)) for t in atk_types if t), default=1.0)
    if len(_TYPE_ATK_CACHE) > 2048:
        _TYPE_ATK_CACHE.clear()
    _TYPE_ATK_CACHE[key] = val
    return val


def _role_kit(pet) -> Tuple[float, ...]:
    """静态/PP 相关的技能定位底座：按 (profile, pp_mask) 缓存。"""
    key = (id(pet.profile), _pp_mask(pet))
    cached = _ROLE_KIT_CACHE.get(key)
    if cached is not None:
        return cached

    prio_clear = 0.0
    any_clear = 0.0
    strong_debuff = 0.0
    protect_void_evade = 0.0
    has_setup = 0.0
    setup_spe = 0.0
    has_heal = 0.0
    has_ctrl = 0.0
    has_dot_burn = 0.0
    has_enabler = 0.0
    has_counter_trade = 0.0
    has_prio_atk = 0.0

    pp_vals: List[float] = []
    all_pp: List[float] = []

    for m in pet.moves:
        pp = m.get("pp")
        pp_max = m.get("pp_max") or pp or 1
        pp_ratio = (float(pp) / float(pp_max)) if pp is not None else 1.0
        all_pp.append(pp_ratio)
        if pp is not None and int(pp) <= 0:
            continue
        power = int(m.get("power") or 0)
        prio = int(m.get("priority") or 0)
        spec = m.get("_spec")
        if spec is None:
            spec = parse_effect(str(m.get("effect") or ""))
            m["_spec"] = spec

        is_key = False
        if power >= 120:
            is_key = True
        if prio > 0 and power > 0:
            has_prio_atk = 1.0
            is_key = True
        if spec.get("clear_opponent_stages") or spec.get("clear_stages") or spec.get("steal_stages"):
            any_clear = 1.0
            is_key = True
            if prio > 0:
                prio_clear = 1.0
        opp_drops = [c for c in spec.get("stat", ()) if c.get("target") == "opponent" and int(c.get("delta", 0)) < 0]
        if sum(-int(c.get("delta", 0)) for c in opp_drops) >= 2 or any(c.get("stat") == "acc" for c in opp_drops):
            strong_debuff = 1.0
            is_key = True
        if (
            spec.get("protect")
            or spec.get("void")
            or spec.get("evade_special")
            or spec.get("damage_cap")
            or spec.get("shield_reflect")
        ):
            protect_void_evade = 1.0
            is_key = True
        self_boosts = [c for c in spec.get("stat", ()) if c.get("target") == "self" and int(c.get("delta", 0)) > 0]
        if self_boosts:
            has_setup = 1.0
            is_key = True
            if any(c.get("stat") == "spe" for c in self_boosts):
                setup_spe = 1.0
        if spec.get("heal_fraction") or spec.get("heal_flat") or spec.get("regen") or spec.get("drain_fraction"):
            has_heal = 1.0
            is_key = True
        st = spec.get("status")
        if st:
            try:
                norm = normalize_status(st["name"])
                if is_control(norm):
                    has_ctrl = 1.0
                elif norm in ("burn", "poison", "frostbite", "leech"):
                    has_dot_burn = 1.0
                is_key = True
            except KeyError:
                pass
        if spec.get("dot"):
            has_dot_burn = 1.0
            is_key = True
        if spec.get("team_crit") or spec.get("next_pet_stages") or spec.get("next_pet_max_hp_cut"):
            has_enabler = 1.0
            is_key = True
        if spec.get("counter") or spec.get("max_hp_fraction_damage") or spec.get("sacrifice_damage"):
            has_counter_trade = 1.0
            is_key = True
        if is_key:
            pp_vals.append(pp_ratio)

    key_pp = (sum(pp_vals) / len(pp_vals)) if pp_vals else ((sum(all_pp) / len(all_pp)) if all_pp else 0.0)
    bulk = min(1.5, (pet.max_hp * 0.5 * (pet.stats.get("def", 0) + pet.stats.get("spd", 0))) / 110_000.0)
    res = (
        prio_clear,
        any_clear,
        strong_debuff,
        protect_void_evade,
        has_setup,
        setup_spe,
        has_heal,
        has_ctrl,
        has_dot_burn,
        has_enabler,
        has_counter_trade,
        has_prio_atk,
        key_pp,
        bulk,
    )
    if len(_ROLE_KIT_CACHE) > 50_000:
        _ROLE_KIT_CACHE.clear()
    _ROLE_KIT_CACHE[key] = res
    return res


def _ordered_team(battle, side: str):
    team = battle.teams[side]
    if not team:
        return []
    active_idx = battle.active[side]
    return [team[active_idx]] + [p for i, p in enumerate(team) if i != active_idx]


def _coverage_and_1v1(ordered_team, opp_alive) -> Tuple[List[float], List[float]]:
    """O(36) 单次遍历同时算出每只精灵的‘核心不可替代性’与‘对敌方存活全队的均胜率’（零拷贝查表）。"""
    n_team = len(ordered_team)
    if not opp_alive or n_team == 0:
        return [0.0] * n_team, [0.5] * n_team
    if _f2._TABLE_LIST is None:
        _f2._table()
    table = _f2._TABLE_LIST
    _row = _f2._row
    my_rows = [_row(p.profile) for p in ordered_team]
    my_hps = [0.0 if p.fainted else p.hp / max(1, p.max_hp) for p in ordered_team]
    drops = [0.0] * n_team
    s_sums = [0.0] * n_team
    for fp in opp_alive:
        rf = _row(fp.profile)
        hp_f = fp.hp / max(1, fp.max_hp)
        b1 = -1.0
        b2 = 0.0
        b1_idx = -1
        for i, p in enumerate(ordered_team):
            if p.fainted:
                continue
            rm = my_rows[i]
            base = 0.5 if (rm is None or rf is None) else table[rm][rf]
            s = base + 0.5 * (my_hps[i] - hp_f)
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            s_sums[i] += s
            if s > b1:
                b2 = b1 if b1 >= 0.0 else 0.0
                b1 = s
                b1_idx = i
            elif s > b2:
                b2 = s
        if b1_idx >= 0:
            drops[b1_idx] += max(0.0, b1 - b2)
    n_opp = len(opp_alive)
    return [min(1.0, (d / n_opp) * 3.0) for d in drops], [ss / n_opp for ss in s_sums]


def _team_entities(battle, side: str) -> List[float]:
    other = _other(side)
    ordered = _ordered_team(battle, side)
    opp_ordered = _ordered_team(battle, other)
    opp_alive = [p for p in opp_ordered if not p.fainted]
    opp_kits = [_role_kit(op) for op in opp_alive]
    opp_has_setup = any(k[4] > 0.0 for k in opp_kits)

    # 对方最高威胁存活点（取最多前 2 只）：有强化核优先看强化核，兼顾最快/高攻手
    top_threats = sorted(
        zip(opp_alive, opp_kits),
        key=lambda ok: (ok[1][4], ok[0].stats.get("spe", 0) + max(ok[0].stats.get("atk", 0), ok[0].stats.get("spa", 0))),
        reverse=True,
    )[:2]

    drops, avg_scores = _coverage_and_1v1(ordered, opp_alive)
    my_kits = [None if p.fainted else _role_kit(p) for p in ordered]
    alive_indices = [i for i, p in enumerate(ordered) if not p.fainted]
    alive_count = len(alive_indices)

    clearer_count = sum(1 for i in alive_indices if my_kits[i][1] > 0.0)
    pivots: List[float] = []
    raw_vecs: List[Optional[List[float]]] = [None] * len(ordered)

    opp_types_all = [tuple(op.profile.types) for op in opp_alive]
    opp_active_idx = battle.active[other]
    opp_active_pet = battle.teams[other][opp_active_idx] if battle.teams[other] else None
    opp_spes = [
        (op.staged("spe") * speed_multiplier(op.status)) if op is opp_active_pet else op.stats.get("spe", 0)
        for op in opp_alive
    ]

    for i, pet in enumerate(ordered):
        if pet.fainted:
            pivots.append(0.0)
            continue
        (
            prio_clear,
            any_clear,
            strong_debuff,
            protect_void_evade,
            has_setup,
            setup_spe,
            has_heal,
            has_ctrl,
            has_dot_burn,
            has_enabler,
            has_counter_trade,
            has_prio_atk,
            key_pp,
            bulk,
        ) = my_kits[i]

        hp_ratio = pet.hp / max(1, pet.max_hp)
        is_active = 1.0 if i == 0 else 0.0
        pet_types = tuple(pet.profile.types)
        pet_spe = (pet.staged("spe") * speed_multiplier(pet.status)) if i == 0 else pet.stats.get("spe", 0)

        if opp_alive:
            n_opp = len(opp_alive)
            worst_taken = max((_worst_type_eff(ot, pet_types) for ot in opp_types_all), default=1.0)
            no_weak = 1.0 if worst_taken <= 1.0 else (0.5 if worst_taken <= 1.5 else 0.0)

            avg_1v1 = avg_scores[i]
            faster_cnt = sum(1 for ospe in opp_spes if pet_spe > ospe)
            spe_adv = faster_cnt / n_opp
            if has_prio_atk > 0.0:
                prio_kill_cnt = sum(1 for op in opp_alive if _priority_and_eff(pet, op)[0] >= op.hp * 0.95)
                prio_finish = max(0.2, prio_kill_cnt / n_opp)
            else:
                prio_finish = 0.0

            if setup_spe > 0.0:
                boosted_spe = pet_spe * 1.5
                boost_outspeed = sum(1 for ospe in opp_spes if boosted_spe > ospe) / n_opp
            else:
                boost_outspeed = spe_adv

            resist_scores = []
            for th, _ in top_threats:
                wt = _worst_type_eff(tuple(th.profile.types), pet_types)
                resist_scores.append(1.0 if wt == 0.0 else (0.75 if wt <= 0.5 else 0.0))
            resist_score = sum(resist_scores) / len(resist_scores)
        else:
            no_weak = 0.5
            avg_1v1 = 0.5
            spe_adv = 0.5
            prio_finish = 0.0
            boost_outspeed = 0.5
            resist_score = 0.0

        lead_stability = (0.45 * no_weak + 0.35 * avg_1v1 + 0.20 * min(1.0, bulk)) * (0.4 + 0.6 * hp_ratio)
        anchor_stay_in = min(
            1.5,
            (0.55 * prio_clear + 0.45 * strong_debuff + 0.50 * protect_void_evade * (0.3 + 0.7 * spe_adv)
             + (0.25 if any_clear > 0.0 and bulk >= 0.85 else 0.0))
            * (0.3 + 0.7 * hp_ratio),
        )
        if not opp_has_setup or any_clear == 0.0:
            anti_sweep_clear = 0.0
        else:
            tier = 1.0 if prio_clear > 0.0 else (0.75 if bulk >= 0.90 else 0.45)
            anti_sweep_clear = tier * hp_ratio
        setup_sweeper = ((0.4 + 0.6 * boost_outspeed) * max(avg_1v1, 0.45) * hp_ratio) if has_setup > 0.0 else 0.0
        defensive_pivot = (0.55 * resist_score + 0.25 * min(1.0, bulk) + 0.20 * has_heal) * hp_ratio
        duelist_1v1 = min(1.5, avg_1v1 * hp_ratio + 0.25 * has_counter_trade * hp_ratio)
        revenge_cleaner = (0.5 * spe_adv + 0.5 * prio_finish) * (0.3 + 0.7 * hp_ratio)
        disruptor_status = (0.65 * has_ctrl * (0.4 + 0.6 * spe_adv) + 0.35 * has_dot_burn) * hp_ratio
        team_enabler = 1.0 if (has_enabler > 0.0 and alive_count > 1 and key_pp > 0.0) else 0.0
        core_irrep = drops[i]

        pivots.append(defensive_pivot)
        raw_vecs[i] = [
            hp_ratio,
            key_pp,
            is_active,
            lead_stability,
            anchor_stay_in,
            anti_sweep_clear,
            setup_sweeper,
            defensive_pivot,
            duelist_1v1,
            revenge_cleaner,
            disruptor_status,
            team_enabler,
            core_irrep,
            0.0,  # unique_role_scarcity 下面补填
        ]

    strong_pivots = sum(1 for pv in pivots if pv >= 0.55)
    out: List[float] = []
    for i in range(TEAM_SLOTS):
        if i >= len(raw_vecs) or raw_vecs[i] is None:
            out.extend([0.0] * ENTITY_DIM)
            continue
        vec = raw_vecs[i]
        kit = my_kits[i]
        scarcity = 0.0
        if opp_has_setup and kit[1] > 0.0 and clearer_count == 1:
            scarcity += 1.0 if kit[0] > 0.0 else 0.7
        if pivots[i] >= 0.55 and strong_pivots == 1:
            scarcity += 0.5
        vec[13] = min(1.0, scarcity)
        out.extend(vec)
    return out


def features_v6e_list(battle, side: str) -> List[float]:
    other = _other(side)
    return features_v5p_list(battle, side) + _team_entities(battle, side) + _team_entities(battle, other)


def features_v6e(battle, side: str) -> np.ndarray:
    return np.asarray(features_v6e_list(battle, side), dtype=np.float32)


def feature_size_v6e() -> int:
    return GLOBAL_DIM + TEAM_SLOTS * 2 * ENTITY_DIM


__all__ = [
    "GLOBAL_DIM",
    "TEAM_SLOTS",
    "ENTITY_DIM",
    "features_v6e",
    "features_v6e_list",
    "feature_size_v6e",
]
