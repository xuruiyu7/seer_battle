# -*- coding: utf-8 -*-
"""精灵特性（ability）→ 被动效果。

来源：赛尔号精灵图鉴·特性（https://wiki.len-chat.ca/index.php?title=特性，oldid=5108）。
当前实现常用特性；0.3% 级别的稀有触发（回神/顽强）暂未实现。
"""

from __future__ import annotations

TYPE_ABILITIES = {
    "流水": "水",
    "飞空": "飞行",
    "炎火": "火",
    "魔幻": "超能",
    "叶绿": "草",
    "碎裂": "地面",
    "战意": "战斗",
    "冰霜": "冰",
    "平衡": "普通",
}

SPECIAL_ABILITIES = {
    "坚硬": [{"kind": "damage_reduction", "value": 0.05}],
    "精准": [{"kind": "accuracy_bonus", "value": 0.05}],
    "回避": [{"kind": "evasion", "value": 0.05}],
    "会心": [{"kind": "crit_bonus", "value": 0.05}],
    "瞬杀": [{"kind": "ohko_chance", "value": 0.03}],
    "反击": [{"kind": "counter_debuff_chance", "value": 0.05}],
    "回神": [{"kind": "low_hp_heal_chance", "value": 0.03, "heal": "full"}],
    "顽强": [{"kind": "survive_lethal_chance", "value": 0.03}],
    "慌张": [{"kind": "counter_status_chance", "value": 0.03, "status": "害怕"}],
    "坚韧": [{"kind": "counter_stat_chance", "value": 0.05, "stat": "spd", "delta": 1}],
    "借风": [{"kind": "counter_stat_chance", "value": 0.05, "stat": "spe", "delta": 1}],
}


def ability_passives(ability: str) -> tuple:
    """返回该特性的被动效果元组。"""
    if not ability or ability == "未开启":
        return ()
    boost_type = TYPE_ABILITIES.get(ability)
    if boost_type:
        return ({"kind": "type_damage_multiplier", "type": boost_type, "value": 1.05},)
    return tuple(SPECIAL_ABILITIES.get(ability, ()))
