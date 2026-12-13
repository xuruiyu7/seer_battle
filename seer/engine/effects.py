# -*- coding: utf-8 -*-
"""把技能效果文本解析成结构化动作（1v1 决斗用）。

覆盖常见写法：

- 能力等级：`改变自身/对手攻击等级+2`、多段用 `；` 分隔，可能带概率；
- 异常状态：`令对方麻痹/中毒/烧伤/冻伤/睡眠/害怕/石化/疲惫`，带概率；
- 回复：`恢复自身最大体力的1/2`、`恢复自身100点体力`、`给予对方伤害的一半回复自身`；
- 清强化/偷强化：`消除对手能力提升状态`、`转化到自己身上`；
- 固定伤害：`额外附加40点固定伤害`；
- 多段：`1回合做2~3次攻击`；
- 先/后手威力、目标半血威力翻倍；
- 保护、必中暴击、反弹。

解析不了的文本返回空 dict（并在 `unknown` 里留原文），由上层决定忽略。
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Dict, List

STAT_MAP = {
    "攻击": "atk",
    "防御": "def",
    "特攻": "spa",
    "特防": "spd",
    "速度": "spe",
    "命中": "acc",
}

STATUS_WORDS = ("麻痹", "中毒", "烧伤", "冻伤", "睡眠", "害怕", "石化", "疲惫", "寄生")


def _chance(prefix: str) -> float:
    match = re.search(r"(\d+)%", prefix)
    return int(match.group(1)) / 100 if match else 1.0


def parse_effect(text: str) -> dict:
    """解析一条技能效果文本。"""
    spec: dict = {"stat": [], "unknown": []}
    if not text:
        return spec
    # “(对草系无效)”这类免疫说明：记下免疫的属性，由引擎在施加状态时检查
    immune = re.search(r"对([\u4e00-\u9fa5、]+?)系无效", text)
    if immune:
        spec["immune_types"] = [t for t in immune.group(1).split("、") if t]
    chunks = [chunk.strip() for chunk in re.split(r"[；;]", text) if chunk.strip()]
    for chunk in chunks:
        if "改变" in chunk and "等级" in chunk:
            match = re.search(r"改变(自身|对手|对方)([^，,。；;]+?)等级([+-]\d)", chunk)
            if not match:
                spec["unknown"].append(chunk)
                continue
            target = "self" if match.group(1) == "自身" else "opponent"
            stats = re.findall(r"(攻击|防御|特攻|特防|速度|命中)", match.group(2))
            delta = int(match.group(3))
            chance = _chance(chunk)
            for stat in stats:
                spec["stat"].append(
                    {"target": target, "stat": STAT_MAP[stat], "delta": delta, "chance": chance}
                )
            continue
        for word in STATUS_WORDS:
            if f"令对方{word}" in chunk or f"令对手{word}" in chunk:
                spec["status"] = {"name": word, "chance": _chance(chunk)}
                break
        else:
            if "吸取对方最大体力" in chunk:
                spec["status"] = {"name": "寄生", "chance": 1.0}
                turns = re.search(r"(\d+)回合", chunk)
                spec["status_duration"] = int(turns.group(1)) if turns else 5
                continue
            if "每回合" in chunk and "恢复自身最大体力的" in chunk:
                turns = re.search(r"(\d+)回合", chunk)
                frac = re.search(r"恢复自身最大体力的(\d+)/(\d+)", chunk)
                if turns and frac:
                    spec["regen"] = {
                        "turns": int(turns.group(1)),
                        "fraction": Fraction(int(frac.group(1)), int(frac.group(2))),
                    }
                continue
            if "恢复自身最大体力的" in chunk:
                match = re.search(r"恢复自身最大体力的(\d+)/(\d+)", chunk)
                if match:
                    spec["heal_fraction"] = Fraction(int(match.group(1)), int(match.group(2)))
                continue
            if re.search(r"恢复自身(\d+)点体力|回复自身(\d+)点体力", chunk):
                match = re.search(r"恢复自身(\d+)点体力|回复自身(\d+)点体力", chunk)
                spec["heal_flat"] = int(match.group(1) or match.group(2))
                continue
            match = re.search(r"伤害(?:数值)?的\s*(\d+)%\s*恢复", chunk)
            if match:
                spec["drain_fraction"] = Fraction(int(match.group(1)), 100)
                continue
            if ("伤害的一半" in chunk or "损伤的一半" in chunk) and "回复" in chunk:
                spec["drain_fraction"] = Fraction(1, 2)
                continue
            if ("伤害的1/4" in chunk or "损伤的1/4" in chunk) and "回复" in chunk:
                spec["drain_fraction"] = Fraction(1, 4)
                continue
            match = re.search(r"随机范围\s*(\d+)\s*[~～-]\s*(\d+)", chunk)
            if match:
                spec["random_power"] = (int(match.group(1)), int(match.group(2)))
                continue
            match = re.search(r"(\d+)\s*回合.*?恢复\s*(\d+)\s*点体力", chunk)
            if match:
                spec["heal_per_turn"] = int(match.group(2))
                spec["heal_per_turn_turns"] = int(match.group(1))
                continue
            match = re.search(r"(\d+)\s*回合.*?技能失效", chunk)
            if match:
                spec["void"] = int(match.group(1))
                continue
            match = re.search(r"(\d+)%\s*(?:概率|几率)?\s*伤害为\s*(\d+)\s*倍", chunk)
            if match:
                spec["damage_multiplier_chance"] = (
                    int(match.group(1)) / 100.0,
                    int(match.group(2)),
                )
                continue
            match = re.search(r"连续使用每次威力增加\s*(\d+).*?最高威力\s*(\d+)", chunk)
            if match:
                spec["ramp_power"] = (int(match.group(1)), int(match.group(2)))
                continue
            match = re.search(r"忽略对手[^，,。；;]*?值?的?\s*(\d+)\s*%", chunk)
            if match:
                spec["ignore_defense_pct"] = int(match.group(1))
                continue
            if "无视对手能力提升" in chunk or "无视对手强化" in chunk:
                spec["pierce_boost"] = True
                continue
            if "不会出现微弱" in chunk:
                spec["no_weakness"] = True
                continue
            match = re.search(r"(\d+)\s*回合内\s*(\S+?)系技能威力为\s*(\d+(?:\.\d+)?)\s*倍", chunk)
            if match:
                spec["field_type_boost"] = (match.group(2), float(match.group(3)), int(match.group(1)))
                continue
            if "消除对手回合类效果" in chunk:
                spec["clear_fields"] = True
                continue
            match = re.search(r"若对手(中毒|烧伤|冻伤|麻痹).*?威力翻倍", chunk)
            if match:
                spec["power_if_target_status"] = (match.group(1), 2)
                continue
            if "消除对手能力提升" in chunk or "令对方所有能力增强效果消失" in chunk:
                spec["clear_opponent_stages"] = True
                continue
            if "转化到自己身上" in chunk:
                spec["steal_stages"] = True
                continue
            if re.search(r"额外附加(\d+)点固定伤害", chunk):
                spec["fixed_damage"] = int(re.search(r"额外附加(\d+)点固定伤害", chunk).group(1))
                chance = _chance(chunk)
                if chance < 1.0:
                    spec["fixed_damage_chance"] = chance
                continue
            if re.search(r"1回合做(\d+)~(\d+)次(?:攻击|进攻)", chunk):
                match = re.search(r"1回合做(\d+)~(\d+)次(?:攻击|进攻)", chunk)
                spec["multi_hit"] = (int(match.group(1)), int(match.group(2)))
                continue
            if "先出手的话威力为2倍" in chunk:
                spec["power_if_first"] = 2.0
                continue
            if "后出手的话威力为2倍" in chunk:
                spec["power_if_last"] = 2.0
                continue
            if "对方体力小于1/2时威力加倍" in chunk:
                spec["power_if_target_low"] = 2.0
                continue
            if "抵挡下" in chunk or "完全抵挡一次攻击" in chunk:
                match = re.search(r"抵挡下?(\d+)?次", chunk)
                spec["protect"] = int(match.group(1)) if match and match.group(1) else 1
                continue
            if ("消耗自身全部体力" in chunk or "失去自身全部体力" in chunk) and "使下一只出战精灵" not in chunk:
                spec["self_faint"] = True  # 灵魂寄托等：自己倒下
                if "必定打出致命一击" not in chunk:
                    continue
            if "使下一只出战精灵" in chunk:
                # “消耗自身全部体力(体力降到0)，使下一只出战精灵的攻击和特攻能力提升1个等级”
                spec["self_faint"] = True
                level = re.search(r"提升(\d+)个等级", chunk)
                names = re.search(r"精灵的(.+?)能力提升", chunk)
                stats = {}
                if names:
                    for part in re.split(r"[和、及]", names.group(1)):
                        key = STAT_MAP.get(part.strip())
                        if key:
                            stats[key] = int(level.group(1)) if level else 1
                spec["next_pet_stages"] = stats
                continue
            if "必定打出致命一击" in chunk:
                if "己方" in chunk:
                    # “己方下2次攻击技能必定打出致命一击”：算在队伍上，换上来的精灵也吃得到
                    match = re.search(r"下(\d+)次", chunk)
                    spec["team_crit"] = int(match.group(1)) if match else 2
                else:
                    spec["guaranteed_crit"] = 2
                continue
            # ---- 2026-11-29 补齐：之前被静默忽略的效果 ----
            if "解除自身的能力下降状态" in chunk:
                spec["clear_self_negative"] = True
                continue
            match = re.search(r"(\d+)回合内每回合都能附加(\d+)点固定伤害", chunk)
            if match:
                spec["flat_bonus_turns"] = (int(match.group(2)), int(match.group(1)))
                continue
            match = re.search(r"(?:(\d+)%概率)?令对手在(\d+)回合内每回合受到(\d+)点固定伤害", chunk)
            if match:
                chance = int(match.group(1)) / 100 if match.group(1) else 1.0
                spec["dot"] = (int(match.group(3)), int(match.group(2)), chance)
                continue
            match = re.search(r"(\d+)回合内特殊攻击对自身必定miss", chunk)
            if match:
                spec["evade_special"] = int(match.group(1))
                continue
            match = re.search(r"(\d+)%令本方(" + "|".join(STATUS_WORDS) + r")", chunk)
            if match:
                spec["self_status"] = (match.group(2), int(match.group(1)) / 100)
                continue
            match = re.search(r"(\d+)回合使对方攻击伤害是正常状态下的(\d+)/(\d+)倍", chunk)
            if match:
                spec["opp_damage_mult"] = (int(match.group(2)) / int(match.group(3)), int(match.group(1)))
                continue
            match = re.search(r"(\d+)回合攻击伤害是正常状态下的(\d+)倍", chunk)
            if match:
                spec["self_damage_mult"] = (float(match.group(2)), int(match.group(1)))
                continue
            match = re.search(r"使用后(\d+)回合攻击击中对象要害概率增加(\d+)/(\d+)", chunk)
            if match:
                spec["crit_bonus"] = (int(match.group(2)) / int(match.group(3)), int(match.group(1)))
                continue
            match = re.search(r"附加所造成伤害值(\d+)%的固定伤害", chunk)
            if match:
                spec["extra_damage_fraction"] = int(match.group(1)) / 100
                continue
            match = re.search(r"(\d+)回合内每回合被攻击所受到的伤害不超过(\d+)", chunk)
            if match:
                spec["damage_cap"] = (int(match.group(2)), int(match.group(1)))
                continue
            match = re.search(r"降低对方(\d+)/(\d+)的hp", chunk, re.I)
            if match:
                spec["max_hp_fraction_damage"] = Fraction(int(match.group(1)), int(match.group(2)))
                continue
            match = re.search(r"将所受的伤害(\d+)倍反馈给对手", chunk)
            if match:
                spec["counter"] = float(match.group(1))
                continue
            match = re.search(r"对方所受伤害的(\d+)/(\d+)会反弹给自己", chunk)
            if match:
                spec["recoil_fraction"] = int(match.group(1)) / int(match.group(2))
                continue
            match = re.search(r"(\d+)回合(?:内)?自(?:身|己)受到(物理|特殊)攻击伤害减半", chunk)
            if match:
                category = "physical" if match.group(2) == "物理" else "special"
                spec["damage_in"] = (category, 0.5, int(match.group(1)))
                continue
            match = re.search(r"(\d+)回合内受到物理攻击时，?有?(\d+)%概率将对手(" + "|".join(STATUS_WORDS) + r")", chunk)
            if match:
                spec["contact_status"] = (match.group(3), int(match.group(2)) / 100, int(match.group(1)))
                continue
            match = re.search(r"若本次攻击造成的伤害小于(\d+)，则自身(攻击|防御|特攻|特防|速度|命中)提升(\d+)个等级", chunk)
            if match:
                spec["stat_if_damage_below"] = (int(match.group(1)), STAT_MAP[match.group(2)], int(match.group(3)))
                continue
            match = re.search(r"(?:对方|对手)处于(" + "|".join(STATUS_WORDS) + r")状态(?:时|则)，?附加(\d+)点", chunk)
            if match:
                spec["bonus_if_target_status"] = (match.group(1), int(match.group(2)))
                continue
            match = re.search(r"恢复(\d+)/(\d+)的体力", chunk)
            if match:
                spec["heal_fraction"] = Fraction(int(match.group(1)), int(match.group(2)))
                continue
            match = re.search(r"先出手时，?1回合自己不会受到对手攻击性技能伤害并反弹对手造成伤害的(\d+)/(\d+)", chunk)
            if match:
                spec["shield_reflect"] = int(match.group(1)) / int(match.group(2))
                continue
            match = re.search(r"击败对方时减少对方下次出战精灵的最大体力(\d+)/(\d+)", chunk)
            if match:
                spec["next_pet_max_hp_cut"] = int(match.group(1)) / int(match.group(2))
                continue
            match = re.search(r"自身HP小于(\d+)/(\d+)时威力为(\d+)倍", chunk, re.I)
            if match:
                spec["power_if_self_low"] = (int(match.group(1)), int(match.group(2)), float(match.group(3)))
                continue
            match = re.search(r"牺牲全部体力给对手造成(\d+)~(\d+)点伤害", chunk)
            if match:
                spec["sacrifice_damage"] = (int(match.group(1)), int(match.group(2)))
                spec["self_faint"] = True
                spec["leave_one"] = "剩下1点体力" in chunk
                continue
            spec["unknown"].append(chunk)
    return spec


__all__ = ["parse_effect", "STAT_MAP", "STATUS_WORDS"]
