# -*- coding: utf-8 -*-
"""人机对弈 AI 建议的战术解释器（严格只使用玩家可见信息与信念推断世界）。"""

from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Set, Tuple

from seer.arena.evaluation import best_hit
from seer.engine.damage import expected_move_damage, stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.status import attack_power_multiplier, is_control, load_rules, normalize_status, speed_multiplier
from seer.engine.types import effectiveness
from seer.sim.battle import Battle

STAGE_CN = {"atk": "攻", "def": "防", "spa": "特攻", "spd": "特防", "spe": "速", "acc": "命中"}
_STATUS_CN = {k: (v or {}).get("name_cn", k) for k, v in load_rules()["status"].items()}
_STATUS_CN["none"] = ""


def _st_cn(name: str) -> str:
    try:
        key = normalize_status(name)
    except KeyError:
        key = name
    return _STATUS_CN.get(key, name)


def _fmt_mult(m: float) -> str:
    if abs(m - round(m)) < 1e-6:
        return f"{int(round(m))}×"
    return f"{round(m, 2):g}×"


def _stab_types(types: List[str]) -> List[str]:
    out = list(types or [])
    if len(out) == 2:
        out.append(out[0] + out[1])
    return out


def _worst_defense_eff(my_types: List[str], foe_types: List[str]) -> float:
    if not my_types or not foe_types:
        return 1.0
    return max(effectiveness(t, my_types) for t in _stab_types(foe_types))


def _best_attack_eff(pet, def_types: List[str]) -> float:
    if not def_types:
        return 1.0
    best = 0.0
    for m in pet.moves:
        if int(m.get("power") or 0) <= 0:
            continue
        if m.get("pp") is not None and int(m["pp"]) <= 0:
            continue
        mtype = m.get("type")
        if mtype not in (None, "", "?"):
            best = max(best, effectiveness(mtype, def_types))
    return best if best > 0 else max(effectiveness(t, def_types) for t in _stab_types(pet.profile.types))


def _effective_move(world: Battle, attacker, defender, move: dict) -> Tuple[int, dict]:
    """返回计入专属 Buff 覆盖与随机威力估算后的 (power, spec)。"""
    power = int(move.get("power") or 0)
    spec = move.get("_spec")
    if spec is None:
        spec = parse_effect(str(move.get("effect") or ""))
    override = attacker.buff.override_for(move["name"]) if attacker.buff is not None else None
    if override:
        if override.get("replace_effects"):
            spec = world._spec_from_effects(override["replace_effects"], attacker, defender)
        if override.get("add_effects"):
            spec = world._merge_spec(spec, world._spec_from_effects(override["add_effects"], attacker, defender))
        if "power" in override:
            power = int(override["power"])
        if "power_delta" in override:
            power = max(1, power + int(override["power_delta"]))
        if "power_formula" in override:
            power = world._power_from_formula(str(override["power_formula"]), attacker, power)
    if power <= 0 and spec.get("random_power"):
        lo_p, hi_p = spec["random_power"]
        power = (int(lo_p) + int(hi_p)) // 2  # 随机威力技能按平均威力估算
    return power, spec


def _foe_threat_damage(foe_pet, me_pet) -> Tuple[float, int]:
    """估算对手最佳一击伤害；对手带 100% 暴击被动/必暴时按会心伤折算。"""
    dmg, pri = best_hit(foe_pet, me_pet)
    has_full_crit = foe_pet.guaranteed_crit > 0 or any(
        p.get("kind") == "crit_rate_override" and float(p.get("value", 0)) >= 1.0
        for p in foe_pet.passives
    )
    if has_full_crit and dmg > 0:
        dmg *= 1.88
    return dmg, pri


def _move_expected_damage(
    battle: Battle,
    side: str,
    attacker,
    defender,
    move: dict,
    spec: Optional[dict] = None,
    power: Optional[int] = None,
) -> Tuple[float, float]:
    """返回 (期望伤害, 属性克制倍率)。只依赖 attacker 与推断世界里的 defender。"""
    if power is None or spec is None:
        power, spec = _effective_move(battle, attacker, defender, move)
    mtype = move.get("type")
    type_mult = effectiveness(mtype, defender.profile.types) if (power > 0 and mtype not in (None, "", "?")) else 1.0

    dmg = 0.0
    if power > 0 and type_mult > 0:
        special = str(move.get("category") or "physical") == "special"
        p = max(1, int(power * attack_power_multiplier("burn"))) if attacker.has_status("burn") else power
        atk = attacker.staged("spa") if special else attacker.staged("atk")
        df = defender.staged("spd") if special else defender.staged("def")
        crit = 1.0 if (battle.team_crit.get(side, 0) > 0 or attacker.guaranteed_crit > 0) else 1 / 16
        dmg = expected_move_damage(
            power=p, atk=max(1, atk), df=max(1, df), type_mult=type_mult,
            stab=stab_multiplier(mtype, attacker.profile.types), crit_rate=crit, level=attacker.profile.level,
        )
        if dmg > 0:
            flat = sum(int(x.get("value", 0)) for x in attacker.passives if x.get("kind") == "attack_flat_damage")
            dmg += flat
        if spec.get("fixed_damage"):
            dmg += float(spec["fixed_damage"]) * float(spec.get("fixed_damage_chance", 1.0))
        if spec.get("max_hp_fraction_damage"):
            dmg += float(spec["max_hp_fraction_damage"]) * defender.max_hp
    else:
        if spec.get("fixed_damage"):
            dmg = float(spec["fixed_damage"]) * float(spec.get("fixed_damage_chance", 1.0))
        elif spec.get("max_hp_fraction_damage"):
            dmg = float(spec["max_hp_fraction_damage"]) * defender.max_hp
        elif spec.get("sacrifice_damage"):
            dmg = float(attacker.hp)
    return dmg, type_mult


def _has_clear_move(pet) -> bool:
    for m in pet.moves:
        if m.get("pp") is not None and int(m["pp"]) <= 0:
            continue
        spec = m.get("_spec") or parse_effect(str(m.get("effect") or ""))
        if spec.get("clear_opponent_stages") or spec.get("clear_stages") or spec.get("steal_stages"):
            return True
    return False


def _format_stat_changes(changes: List[dict], target: str, positive: bool) -> str:
    parts = []
    for c in changes or ():
        if c.get("target") != target:
            continue
        d = int(c.get("delta", 0))
        if (positive and d > 0) or (not positive and d < 0):
            parts.append(f"{STAGE_CN.get(c.get('stat', ''), c.get('stat', ''))}{d:+d}")
    if len(parts) >= 5 and len({c.get("delta") for c in changes if c.get("target") == target}) == 1:
        d = int(next(c["delta"] for c in changes if c.get("target") == target))
        return f"全属性{d:+d}"
    return "、".join(parts)


def _win_label(win_prob: float) -> str:
    if win_prob >= 0.72:
        return "大优"
    if win_prob >= 0.58:
        return "小优"
    if win_prob > 0.42:
        return "均势"
    if win_prob > 0.28:
        return "小劣"
    return "大劣"


def _mask_opp_pred(
    decision: dict,
    battle: Battle,
    ai_side: str,
    revealed_ai_slots: Set[int],
    action_text_fn: Callable[[str, dict, bool], str],
) -> Tuple[List[dict], float]:
    """聚合对手预测分布，严格屏蔽未登场精灵。返回 (top_list, opp_switch_prob)。"""
    grouped: Dict[str, float] = {}
    switch_prob = 0.0
    for act, prob in zip(decision.get("opponent_actions") or (), decision.get("opponent_strategy") or ()):
        p = float(prob)
        if p <= 0:
            continue
        kind = act.get("kind")
        if kind == "switch":
            switch_prob += p
            slot = int(act["slot"]) - 1
            text = action_text_fn(ai_side, act, True) if slot in revealed_ai_slots else "换上未登场的精灵"
        elif kind == "replace":
            slot = int(act["slot"]) - 1
            if slot in revealed_ai_slots:
                text = action_text_fn(ai_side, act, True)
            else:
                text = "派出未登场的精灵"
        else:
            text = action_text_fn(ai_side, act, True)
        grouped[text] = grouped.get(text, 0.0) + p
    ranked = sorted(grouped.items(), key=lambda kv: -kv[1])
    top = [{"text": t, "prob": round(p, 3)} for t, p in ranked[:3] if p >= 0.08]
    return top, switch_prob


def _explain_move(
    world: Battle,
    me_side: str,
    ai_side: str,
    me_pet,
    foe_pet,
    move_name: str,
    pending_ai: bool,
    opp_switch_prob: float,
) -> str:
    move = me_pet.move_by_name(move_name)
    if move is None:
        return "综合多步搜索评估，该招式在当前局面的期望胜率更高"
    spec = move.get("_spec") or parse_effect(str(move.get("effect") or ""))
    power, spec = _effective_move(world, me_pet, foe_pet, move)
    pri = me_pet.priority_of(move_name)
    foe_name = foe_pet.profile.name

    self_up = _format_stat_changes(spec.get("stat") or [], "self", True)
    foe_down = _format_stat_changes(spec.get("stat") or [], "opponent", False)
    is_clear = bool(spec.get("clear_opponent_stages") or spec.get("clear_stages") or spec.get("steal_stages"))
    is_heal = bool(spec.get("heal_fraction") or spec.get("heal_flat") or spec.get("regen"))
    is_protect = bool(spec.get("protect") or spec.get("void_turns") or spec.get("evade_special") or spec.get("shield"))
    is_counter = bool(spec.get("counter"))
    is_sacrifice = bool(spec.get("self_faint") or spec.get("team_crit") or spec.get("next_pet_stages"))
    st_spec = spec.get("status")
    st_name = st_spec.get("name", "") if isinstance(st_spec, dict) else ""
    st_is_ctrl = False
    if st_name:
        try:
            st_is_ctrl = is_control(normalize_status(st_name))
        except KeyError:
            st_is_ctrl = False

    # 对手待替补的特殊回合
    if pending_ai:
        if is_sacrifice:
            return "对手精灵倒下待替补，趁空档牺牲留遗产（必暴/强化），为后排创造推队机会"
        if self_up:
            return f"对手刚倒下正在选替补，趁换人空档强化（{self_up}），抢占下一回合节奏"
        if is_heal:
            return "对手待替补，趁空档先回复体力，保持健康血线迎接新上场的对手"
        if st_name or spec.get("dot"):
            return f"对手待替补，预判对方新上场精灵并提前挂上{_st_cn(st_name) or '持续消耗'}施压"
        if power > 0:
            return f"对手待替补，直接压制输出（{move.get('type', '')}系威力 {power}），防止对方新宠无伤强化"
        return "对手刚倒下待替补，趁换人空档提前布局控场或建立状态优势"

    # 正常对位回合：全在 map_world 上算（不偷看真实隐藏配置）
    dmg, type_mult = _move_expected_damage(world, me_side, me_pet, foe_pet, move, spec, power)
    dmg_cur_pct = dmg / max(1, foe_pet.hp) * 100.0
    dmg_max_pct = dmg / max(1, foe_pet.max_hp) * 100.0
    foe_best_dmg, foe_best_pri = _foe_threat_damage(foe_pet, me_pet)
    foe_can_ko_me = foe_best_dmg >= me_pet.hp * 0.95
    me_hp_pct = round(me_pet.hp / max(1, me_pet.max_hp) * 100)
    me_spe = me_pet.staged("spe") * speed_multiplier(me_pet.status)
    foe_spe = foe_pet.staged("spe") * speed_multiplier(foe_pet.status)
    me_faster = me_spe > foe_spe
    foe_boosts = [f"{STAGE_CN[k]}+{v}" for k, v in foe_pet.stages.as_dict().items() if v > 0]
    has_crit = world.team_crit.get(me_side, 0) > 0 or me_pet.guaranteed_crit > 0

    reasons: List[str] = []

    # 1. 牺牲/遗产类
    if is_sacrifice:
        if spec.get("team_crit"):
            reasons.append("牺牲自身为下一只出战精灵存下必暴，强行制造后排爆发/推队机会")
        elif spec.get("next_pet_stages"):
            reasons.append("牺牲自身将能力强化传递给下一只出战精灵，换取后排推队节奏")
        else:
            reasons.append("以命换血/强行压低对手血线，为后排收割铺路")

    # 2. 消强（对手已强化时优先级最高）
    if is_clear and foe_boosts:
        reasons.append(f"对手已强化（{'、'.join(foe_boosts[:3])}），优先消强打断对方推队节奏")

    # 3. 攻击技能（含先制、斩杀、克制、必暴）
    if power > 0:
        can_ko = dmg_cur_pct >= 88.0
        sure_ko = dmg_cur_pct >= 108.0
        ko_word = "预计直接击倒" if sure_ko else "有较大机会击倒（看伤害浮动/会心）"
        ko_note = "伤害远超其剩余体力" if dmg_cur_pct >= 150 else f"约 {round(dmg_cur_pct)}% 剩余体力"
        # 对手是否也有同等或更高先制的攻击技（按推断配置）
        foe_prio_moves = [
            m for m in foe_pet.moves
            if int(m.get("power") or 0) > 0 and (m.get("pp") is None or int(m["pp"]) > 0)
            and foe_pet.priority_of(m["name"]) >= max(1, pri)
        ]
        mult_txt = f"{_fmt_mult(type_mult)}克制" if type_mult >= 1.5 else (f"{_fmt_mult(type_mult)}微弱" if 0 < type_mult < 1 else "")
        if type_mult == 0:
            reasons.append(f"虽对当前 {foe_name} 无效，但可预判对手换人（换人率约 {round(opp_switch_prob*100)}%）提前打向后排")
        elif can_ko:
            if pri > 0:
                if foe_prio_moves and not me_faster:
                    reasons.append(
                        f"先制+{pri} {ko_word} {foe_name}（{ko_note}）；但对手也有先制技（{foe_prio_moves[0]['name']}）且更快，"
                        f"对方若也用先制则仍是对方先手"
                    )
                elif not me_faster:
                    reasons.append(f"对手速度更快，用先制+{pri} 抢先出手，{ko_word} {foe_name}（{ko_note}）")
                else:
                    reasons.append(f"先制+{pri} 抢出手{ko_word}残血 {foe_name}（{ko_note}），避免被对手先制反杀")
            elif me_faster:
                lead = f"{mult_txt}且" if mult_txt else ""
                reasons.append(f"{lead}速度占优，{ko_word} {foe_name}（{ko_note}）")
            else:
                lead = f"{mult_txt}，" if mult_txt else ""
                if foe_can_ko_me:
                    reasons.append(f"{lead}能打掉 {foe_name}（{ko_note}），但我方后手且可能先被一击带走，打不打得出这一下要看对手出招")
                else:
                    reasons.append(f"{lead}抗住对手一击后{ko_word} {foe_name}（{ko_note}）")
        else:
            if pri > 0:
                if foe_can_ko_me and not me_faster:
                    reasons.append(f"对手更快且可一击带走我方，用先制+{pri} 抢在倒下前压低 {foe_name} 约 {round(dmg_max_pct)}% 血条")
                else:
                    reasons.append(f"先制+{pri} 稳定抢先压血（预计打约 {round(dmg_max_pct)}% 血条）")
            elif type_mult >= 1.5:
                reasons.append(f"{mult_txt}优势明显，预计削减 {foe_name} 约 {round(dmg_max_pct)}% 血条")
            elif type_mult < 1:
                if opp_switch_prob >= 0.22:
                    reasons.append(f"虽对 {foe_name} 仅 {mult_txt}，但预判对手可能换人，用于兼顾压制后排")
                elif is_clear or st_name or self_up or foe_down:
                    reasons.append(f"虽然属性微弱，但主要看重其附加效果来限制 {foe_name}")
                else:
                    reasons.append(f"对 {foe_name} 预计打约 {round(dmg_max_pct)}% 血条，在当前对位下输出/换血最划算")
            else:
                reasons.append(f"稳定压制 {foe_name}（预计打约 {round(dmg_max_pct)}% 血条）")
        if has_crit and type_mult > 0:
            reasons.append("吃满必暴伤害加成")
        if spec.get("drain_fraction"):
            reasons.append("附带吸血续航")
        if spec.get("heal_on_ko") and can_ko:
            reasons.append("击败对手可回复自身体力")

    # 4. 非攻击类核心效果
    if not reasons or power == 0:
        if is_counter:
            if not foe_can_ko_me:
                reasons.append(f"我方预计能扛住 {foe_name} 一击，用反击技高倍反杀对手强攻")
            else:
                reasons.append("博弈对手使用非致死攻击技，以反击技制造翻盘伤害")
        if is_protect:
            reasons.append(f"挡掉 {foe_name} 本回合高威胁爆发并试探出招，拖回合/保血线")
        if self_up:
            if foe_can_ko_me:
                reasons.append(f"注意：{foe_name} 当前可一击带走我方，强化（{self_up}）风险很高，只在对方换人或出属性技时才有收益")
            elif opp_switch_prob >= 0.25:
                reasons.append(f"预判对手有约 {round(opp_switch_prob*100)}% 概率换人，趁空档强化（{self_up}）")
            elif me_hp_pct >= 55:
                reasons.append(f"当前血线健康（{me_hp_pct}%）且不易被秒，借机强化（{self_up}）争取后续推队")
            else:
                reasons.append(f"常规对攻难以破局，借强化（{self_up}）拉开输出/速度差")
            if power == 0 and has_crit:
                drain_name = next(
                    (
                        m["name"]
                        for m in me_pet.moves
                        if (m.get("pp") is None or int(m["pp"]) > 0)
                        and (m.get("_spec") or parse_effect(str(m.get("effect") or ""))).get("drain_fraction")
                    ),
                    None,
                )
                if drain_name:
                    reasons.append(f"保留必暴次数，强化后下回合可配合 {drain_name} 必暴高伤并回血推队")
                else:
                    reasons.append("强化不消耗必暴次数，下回合可直接必暴爆发推队")
        if is_clear and not foe_boosts:
            reasons.append("防对手本回合强化并压制对手增益节奏")
        if is_heal:
            reasons.append(f"当前血量偏低（{me_hp_pct}%），先回复稳住站场血线")
        if st_name:
            cn = _st_cn(st_name)
            if st_is_ctrl:
                speed_hint = "速度占优，" if me_faster else ""
                reasons.append(f"{speed_hint}尝试附加{cn}控场，直接打乱 {foe_name} 进攻与强化节奏")
            else:
                reasons.append(f"附加{cn}持续消耗，压低 {foe_name} 站场能力")
        if foe_down:
            reasons.append(f"弱化对手（{foe_down}），削弱 {foe_name} 威胁并逼迫换人")
        if spec.get("dot") or (power == 0 and (spec.get("fixed_damage") or spec.get("max_hp_fraction_damage"))):
            reasons.append(f"无视防御与抗性稳定削减 {foe_name} 血量")

    # 攻击技同时附带的增益/控场补充
    if power > 0:
        extras = []
        if self_up:
            extras.append(f"附带强化({self_up})")
        if foe_down:
            extras.append(f"附带弱化({foe_down})")
        if st_name and st_is_ctrl:
            extras.append(f"有概率附加{_st_cn(st_name)}控场")
        if extras and len(reasons) < 2:
            reasons.append("、".join(extras))

    if not reasons:
        reasons.append("经多步推演综合胜率最高，兼顾当前对位与后续换人展开")
    text = "；".join(reasons[:2])
    if not pending_ai and me_pet.active_statuses().get("sleep", 0) > 0:
        text = f"注意：当前睡眠，仅当对手先手造成伤害打醒我方时本招才会出手，否则本回合直接跳过；{text}"
    return text


def _explain_switch(
    world: Battle,
    me_side: str,
    ai_side: str,
    me_active,
    target,
    foe_active,
    pending_ai: bool,
) -> str:
    t_name = target.profile.name
    m_name = me_active.profile.name
    if pending_ai:
        return f"趁对手待替补主动换上 {t_name}，提前把更有压制力的主力/联防点摆到场上"

    foe_name = foe_active.profile.name
    me_def = _worst_defense_eff(me_active.profile.types, foe_active.profile.types)
    t_def = _worst_defense_eff(target.profile.types, foe_active.profile.types)
    t_off = _best_attack_eff(target, foe_active.profile.types)
    foe_dmg_me, _ = _foe_threat_damage(foe_active, me_active)
    foe_can_ko_me = foe_dmg_me >= me_active.hp * 0.95
    me_hp_pct = round(me_active.hp / max(1, me_active.max_hp) * 100)
    t_hp_pct = round(target.hp / max(1, target.max_hp) * 100)
    t_spe = target.stats.get("spe", 0)
    foe_spe = foe_active.staged("spe") * speed_multiplier(foe_active.status)
    foe_boosted = any(v > 0 for v in foe_active.stages.as_dict().values())

    # 离开当前精灵的原因
    leave_parts = []
    if me_def >= 2.0:
        leave_parts.append(f"{m_name} 被 {foe_name} {_fmt_mult(me_def)}克制")
    elif foe_can_ko_me:
        leave_parts.append(f"{m_name} 面临被 {foe_name} 击倒的风险")
    if me_active.active_statuses():
        st_names = "、".join(_st_cn(s) for s in me_active.active_statuses())
        leave_parts.append(f"换下可清空自身的{st_names}状态")
    elif any(v < 0 for v in me_active.stages.as_dict().values()):
        leave_parts.append("换下可清空自身能力弱化")
    elif me_hp_pct <= 35 and not leave_parts:
        leave_parts.append(f"保住残血的 {m_name}（{me_hp_pct}%）留作后续先手收割或炮灰")

    # 选这只替补的原因
    pick_parts = []
    if t_hp_pct <= 28 and me_hp_pct >= 55 and t_def >= 1.0:
        pick_parts.append(f"让残血 {t_name}（{t_hp_pct}%）充当炮灰吃伤害，保核心并争取无伤上场机会")
    else:
        if t_def == 0:
            pick_parts.append(f"免疫 {foe_name} 本系攻击")
        elif t_def < 1.0:
            pick_parts.append(f"对 {foe_name} 本系仅受 {_fmt_mult(t_def)} 抗性联防")
        if t_off >= 1.5:
            pick_parts.append(f"反打最高 {_fmt_mult(t_off)} 克制")
        if foe_boosted and _has_clear_move(target):
            pick_parts.append("手握消强可断对手强化")
        elif t_spe > foe_spe:
            pick_parts.append("上场后速度占优可抢先手")

    leave_txt = "，".join(leave_parts[:2])
    pick_txt = "、".join(pick_parts[:2])
    if leave_txt and pick_txt:
        return f"{leave_txt}；换上 {t_name}（{pick_txt}）稳住局面"
    if pick_txt:
        return f"换上 {t_name}（{pick_txt}）抢回对位主动权"
    if leave_txt:
        return f"{leave_txt}，换上 {t_name} 调整对位节奏"
    return f"换上 {t_name} 优化当前对位并衔接后续攻防节奏"


def _explain_replace(
    world: Battle,
    me_side: str,
    ai_side: str,
    target,
    move_name: Optional[str],
    foe_active,
    pending_ai: bool,
    opp_switch_prob: float,
) -> str:
    t_name = target.profile.name
    if pending_ai:
        base = f"双方同时选替补，派出 {t_name}（血量 {round(target.hp / max(1, target.max_hp) * 100)}%）抢占首发对位"
        if move_name:
            mv = _explain_move(world, me_side, ai_side, target, foe_active, move_name, True, opp_switch_prob)
            return f"{base}；{mv}"
        return base

    foe_name = foe_active.profile.name
    t_def = _worst_defense_eff(target.profile.types, foe_active.profile.types)
    t_off = _best_attack_eff(target, foe_active.profile.types)
    t_spe = target.stats.get("spe", 0)
    foe_spe = foe_active.staged("spe") * speed_multiplier(foe_active.status)
    foe_boosted = any(v > 0 for v in foe_active.stages.as_dict().values())

    traits = []
    if t_off >= 1.5:
        traits.append(f"最高 {_fmt_mult(t_off)} 克制 {foe_name}")
    if t_def == 0:
        traits.append("免疫本系")
    elif t_def < 1.0:
        traits.append(f"{_fmt_mult(t_def)} 抗性")
    if foe_boosted and _has_clear_move(target):
        traits.append("带消强")
    elif t_spe > foe_spe:
        traits.append("速度占优")

    head = f"派 {t_name} 上场" + (f"（{'、'.join(traits[:2])}）" if traits else "")
    if move_name:
        mv_reason = _explain_move(world, me_side, ai_side, target, foe_active, move_name, False, opp_switch_prob)
        return f"{head}；{mv_reason}"
    return head


def explain_hint(
    battle: Battle,
    map_world: Battle,
    decision: dict,
    me_side: str,
    ai_side: str,
    revealed_ai_slots: Set[int],
    action_text_fn: Callable[[str, dict, bool], str],
) -> dict:
    """把策略搜索输出转成前端可直接展示的“本回合 AI 建议 + 胜率 + 对手预判 + 逐条战术解释”。"""
    val = float(decision.get("value", 0.0))
    win_prob = max(0.0, min(1.0, (val + 1.0) / 2.0))
    pending_me = bool(battle.pending.get(me_side))
    pending_ai = bool(battle.pending.get(ai_side))

    opp_pred, opp_switch_prob = _mask_opp_pred(decision, battle, ai_side, revealed_ai_slots, action_text_fn)

    actions = list(decision.get("actions") or [])
    strategy = [float(p) for p in (decision.get("strategy") or [])]
    a_vals = decision.get("action_values")
    if a_vals is None or len(a_vals) != len(actions):
        a_vals = [val] * len(actions)
    else:
        a_vals = [float(v) for v in a_vals]
    raw_visits = decision.get("action_visits")
    a_vis = (
        [float(v) for v in raw_visits]
        if raw_visits is not None and len(raw_visits) == len(actions)
        else [None] * len(actions)
    )

    ranked = sorted(zip(actions, strategy, a_vals, a_vis), key=lambda x: -x[1])
    support = [(a, p, q, v) for a, p, q, v in ranked if p >= 0.02]
    if not support and ranked:
        support = [ranked[0]]
    support_ids = {id(a) for a, _, _, _ in support}
    # 推荐比例之外的招：优先取有足够模拟样本且胜率最高的 2 个作对照，避开 1-2 次暴击偶发噪点
    others = sorted(
        [(a, p, q, v) for a, p, q, v in ranked if id(a) not in support_ids],
        key=lambda x: (-(1 if (x[3] is None or x[3] >= 8.0) else 0), -x[2]),
    )
    top_items = support[:6] + others[: max(0, min(2, 7 - len(support[:6])))]

    pair_values = decision.get("pair_values") or {}
    opp_map = decision.get("opponent_action_map") or {}
    risky_keys = set(decision.get("risky_actions") or [])
    risky_ids = {id(a) for a in actions if json.dumps(a, sort_keys=True, ensure_ascii=False) in risky_keys}
    if risky_ids:
        # 风险招优先列入“不推荐”对照，让你看到为什么不打它
        risky_items = [t for t in ranked if id(t[0]) in risky_ids and id(t[0]) not in support_ids]
        rest = [t for t in others if id(t[0]) not in risky_ids]
        others = sorted(risky_items, key=lambda x: -x[2]) + rest
        top_items = support[:6] + others[: max(0, min(3, 8 - len(support[:6])))]

    def _opp_text(okey: str) -> str:
        act = opp_map.get(okey)
        if act is None:
            return ""
        kind = act.get("kind")
        if kind in ("switch", "replace") and int(act["slot"]) - 1 not in revealed_ai_slots:
            return "换上未登场的精灵" if kind == "switch" else "派出未登场的精灵"
        return action_text_fn(ai_side, act, True)

    best_win = max(0.0, min(1.0, (support[0][2] + 1.0) / 2.0)) if support else win_prob
    me_active = map_world.teams[me_side][map_world.active[me_side]]
    foe_active = map_world.teams[ai_side][map_world.active[ai_side]]
    ctrl_statuses = (
        [st for st, turns in me_active.active_statuses().items() if is_control(st) and turns > 0]
        if not pending_me
        else []
    )
    hard_ctrl = next((st for st in ctrl_statuses if st != "sleep"), None)
    has_sleep = "sleep" in ctrl_statuses

    options = []
    for rank, (action, prob, q_val, _visits) in enumerate(top_items):
        opt_win = max(0.0, min(1.0, (q_val + 1.0) / 2.0))
        kind = action.get("kind")
        if kind == "move":
            reason = _explain_move(
                map_world, me_side, ai_side, me_active, foe_active,
                action["move"], pending_ai, opp_switch_prob,
            )
        elif kind == "switch":
            target = map_world.teams[me_side][int(action["slot"]) - 1]
            reason = _explain_switch(map_world, me_side, ai_side, me_active, target, foe_active, pending_ai)
        elif kind == "replace":
            target = map_world.teams[me_side][int(action["slot"]) - 1]
            reason = _explain_replace(
                map_world, me_side, ai_side, target, action.get("move"),
                foe_active, pending_ai, opp_switch_prob,
            )
        elif kind == "pass":
            reason = "当前精灵技能 PP 已耗尽，只能跳过本回合"
        else:
            reason = "综合多步推演在当前局面下期望胜率较高"

        in_support = prob >= 0.02
        mk = json.dumps(action, sort_keys=True, ensure_ascii=False)
        counter_text, counter_win = "", None
        row = pair_values.get(mk)
        if row:
            okey, v = min(row.items(), key=lambda kv: kv[1])
            counter_text = _opp_text(okey)
            counter_win = round(max(0.0, min(1.0, (float(v) + 1.0) / 2.0)), 3)
        if rank > 0 or not in_support:
            diff_pct = (best_win - opt_win) * 100.0
            if not in_support and mk in risky_keys and counter_text and counter_win is not None:
                reason += f"（不推荐：胜率虽接近，但对手若{counter_text}则只剩 {counter_win * 100:.1f}%，风险更大）"
            elif not in_support:
                if diff_pct >= 0.5:
                    reason += f"（不推荐：搜索期望胜率约低首选 {diff_pct:.1f}%）"
                else:
                    reason += "（不推荐：搜索访问占比极低，综合收益不如首选）"
            elif diff_pct > 2.5:
                reason += f"（备选变化，胜率约低首选 {diff_pct:.1f}%）"
            elif diff_pct < -1.0:
                reason += "（多世界模拟胜率略高，但综合搜索倾向低于首选）"
            else:
                reason += "（与首选胜率接近，可按比例混用防被对手读招）"

        options.append({
            "action": action,
            "text": action_text_fn(me_side, action, False),
            "prob": round(prob, 3),
            "win_prob": round(opt_win, 3),
            "recommended": in_support,
            "counter_text": counter_text,
            "counter_win": counter_win,
            "reason": reason,
        })

    if hard_ctrl:
        ctrl_cn = _st_cn(hard_ctrl)
        foe_best_dmg, _ = _foe_threat_damage(foe_active, me_active)
        foe_can_ko_me = foe_best_dmg >= me_active.hp * 0.95
        merged: List[dict] = []
        move_groups: Dict[bool, List[dict]] = {}
        for opt in options:
            if opt["action"].get("kind") == "move":
                rec_flag = bool(opt["recommended"])
                if rec_flag not in move_groups:
                    move_groups[rec_flag] = [opt]
                    merged.append(opt)
                else:
                    move_groups[rec_flag].append(opt)
            else:
                merged.append(opt)
        options = []
        for opt in merged:
            if opt["action"].get("kind") != "move":
                options.append(opt)
                continue
            rec_flag = bool(opt["recommended"])
            grp = move_groups[rec_flag]
            best_opt = max(grp, key=lambda x: x["prob"])
            prob_sum = round(sum(x["prob"] for x in grp), 3)
            w_sum = sum(x["prob"] for x in grp)
            if w_sum > 0:
                avg_win = round(sum(x["prob"] * x["win_prob"] for x in grp) / w_sum, 3)
            else:
                avg_win = round(sum(x["win_prob"] for x in grp) / len(grp), 3)
            if foe_can_ko_me and rec_flag:
                ctrl_reason = (
                    f"当前处于{ctrl_cn}状态，本回合选任何技能都会直接无法行动；"
                    f"推荐留场实质是「卖掉当前 {me_active.profile.name} 吃伤害」，"
                    f"换取下回合后排主力无伤上场（避免现在硬换白挨 {foe_active.profile.name} 一击；"
                    f"若不想送掉，可主动换人立刻解控）"
                )
            elif foe_can_ko_me and not rec_flag:
                ctrl_reason = (
                    f"当前处于{ctrl_cn}状态，本回合选任何技能都会直接无法行动，"
                    f"留场相当于白送回合/送掉 {me_active.profile.name}，建议换人解控"
                )
            else:
                ctrl_reason = (
                    f"当前处于{ctrl_cn}状态，本回合选任何技能都会直接无法行动，"
                    f"留场仅用于扛过本回合消耗控制时长（换人可立刻解控）"
                )
            options.append({
                "action": best_opt["action"],
                "text": f"留场跳过（{ctrl_cn}无法出招，任选一招）",
                "prob": prob_sum,
                "win_prob": avg_win,
                "recommended": rec_flag,
                "counter_text": best_opt.get("counter_text", ""),
                "counter_win": best_opt.get("counter_win"),
                "reason": ctrl_reason,
            })

    # 一句话局面摘要
    foe_boosts = [f"{STAGE_CN[k]}+{v}" for k, v in foe_active.stages.as_dict().items() if v > 0]
    summary_parts = [f"当前局面{_win_label(win_prob)}（胜率约 {round(win_prob * 100)}%）"]
    if hard_ctrl:
        summary_parts.append(f"当前处于{_st_cn(hard_ctrl)}状态，本回合选任意技能都会直接跳过（换人可立刻解控）")
    elif has_sleep:
        summary_parts.append("当前处于睡眠状态，未被先手打醒前无法出手（换人可立刻醒来）")
    if pending_me and pending_ai:
        summary_parts.append("双方同时选替补，重点抢对位与先手权")
    elif pending_me:
        summary_parts.append(f"我方待替补，需选针对 {foe_active.profile.name} 的救场点")
    elif pending_ai:
        summary_parts.append("对手待替补，可趁换人空档强化、压血或调对位")
    elif foe_boosts:
        summary_parts.append(f"警惕对手强化（{'、'.join(foe_boosts[:3])}）")
    elif opp_switch_prob >= 0.30:
        summary_parts.append(f"预判对手较可能换人（约 {round(opp_switch_prob * 100)}%）")

    return {
        "turn": battle.turn,
        "next_turn": battle.turn + 1,
        "value": round(val, 3),
        "win_prob": round(win_prob, 3),
        "win_label": _win_label(win_prob),
        "summary": "；".join(summary_parts),
        "opponent_pred": opp_pred,
        "options": options,
    }


__all__ = ["explain_hint"]
