# -*- coding: utf-8 -*-
"""对战记录格式 v1：人工边打边记的纯文本，解析成统一的 dict。

示例（`#` 后为注释）::

    # 赛尔号对战记录 v1
    p1: 300 306_鲁斯王_b 359 303 587 907   # 序号或 data/pets 文件名，按顺序，第一只首发
    p2: 125 804 274 429 216 570

    1 p1 圣灵魔闪光 292          # 回合 行动方 技能 伤害（同回合按实际出手顺序写）
    1 p2 水流喷射 112 会心
    2 p1 换 3                    # 主动换人：换上第 3 只
    2 p2 山崩裂 miss             # 未命中
    2 p2 生命 -                  # 属性技/不记伤害写 -
    3 p1 闪光一击 401 状态=麻痹    # 对方被附加了异常
    4 p2 替补 4                  # 上回合倒下：本回合派第 4 只上场（与它的技能行同一回合）
    4 p1 无法行动                # 被麻痹/睡眠等控制，本回合没出手（可省略）
    3 hp p1=300 p2=1200          # 可选：回合结束时看到的当前血量

伤害写“这个技能造成的总伤害”（多段写合计）。标记：
- `会心`/`crit`（多段时表示至少一段会心）、`miss`/`未命中`；
- `状态=<异常名>`：对方被附加了异常；
- `能力=<能力名>`：概率强化/弱化触发了（如“20% 特攻+1”触发写 `能力=特攻`），能力名可写
  攻击/防御/特攻/特防/速度/命中 或 atk/def/spa/spd/spe/acc；
- `触发=<被动名>`：概率被动触发了（ohko_chance、survive_lethal_chance、low_hp_heal_chance、
  counter_status_chance、counter_stat_chance、counter_debuff_chance）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

SIDES = ("p1", "p2")
CRIT_TOKENS = {"会心", "crit", "致命"}
MISS_TOKENS = {"miss", "未命中", "闪避"}
SWITCH_TOKENS = {"换", "switch"}
REPLACE_TOKENS = {"替补", "replace"}
SKIP_TOKENS = {"无法行动", "skip"}
PASS_TOKENS = {"无操作", "pass"}
STAT_NAMES = {"攻击": "atk", "防御": "def", "特攻": "spa", "特防": "spd", "速度": "spe", "命中": "acc",
              "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe", "acc": "acc"}
STAT_LABELS = {"atk": "攻击", "def": "防御", "spa": "特攻", "spd": "特防", "spe": "速度", "acc": "命中"}
#: 引擎事件标记 → 记录里的 触发=<被动名>
EVENT_PROCS = {"ohko": "ohko_chance", "survived": "survive_lethal_chance", "low_hp_heal": "low_hp_heal_chance",
               "counter_status": "counter_status_chance", "counter_buff": "counter_stat_chance",
               "counter_debuff": "counter_debuff_chance"}


class RecordError(ValueError):
    pass


def _new_turn(number: int) -> dict:
    return {"turn": number, "actions": [], "hp": {}}


def parse_text(text: str) -> dict:
    record: dict = {"version": 1, "teams": {}, "turns": [], "meta": {}}
    turns: Dict[int, dict] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head = re.match(r"^(p1|p2|seed|date|note)\s*:\s*(.*)$", line)
        if head:
            key, value = head.groups()
            if key in SIDES:
                record["teams"][key] = value.split()
            else:
                record["meta"][key] = value
            continue
        tokens = line.split()
        if not tokens[0].isdigit():
            raise RecordError(f"第 {lineno} 行：应以回合号开头：{raw!r}")
        number = int(tokens[0])
        turn = turns.setdefault(number, _new_turn(number))
        if len(tokens) < 2:
            raise RecordError(f"第 {lineno} 行：缺少内容")
        if tokens[1] == "hp":
            for item in tokens[2:]:
                side, _, value = item.partition("=")
                if side not in SIDES or not value.isdigit():
                    raise RecordError(f"第 {lineno} 行：hp 写法应为 p1=数字：{item!r}")
                turn["hp"][side] = int(value)
            continue
        side = tokens[1]
        if side not in SIDES or len(tokens) < 3:
            raise RecordError(f"第 {lineno} 行：应为 `回合 p1|p2 技能 ...`：{raw!r}")
        if tokens[2] in SKIP_TOKENS:
            turn["actions"].append({"side": side, "kind": "skip", "line": lineno})
            continue
        if tokens[2] in PASS_TOKENS:
            turn["actions"].append({"side": side, "kind": "pass", "line": lineno})
            continue
        if tokens[2] in SWITCH_TOKENS or tokens[2] in REPLACE_TOKENS:
            if len(tokens) != 4 or not tokens[3].isdigit():
                raise RecordError(f"第 {lineno} 行：换人写法 `回合 p1 换 3`：{raw!r}")
            kind = "switch" if tokens[2] in SWITCH_TOKENS else "replace"
            turn["actions"].append({"side": side, "kind": kind, "slot": int(tokens[3]), "line": lineno})
            continue
        action = {"side": side, "kind": "move", "move": tokens[2], "line": lineno,
                  "damage": None, "crit": False, "miss": False, "status": None, "procs": [], "stat_procs": []}
        for token in tokens[3:]:
            if token.isdigit():
                action["damage"] = int(token)
            elif token == "-":
                pass
            elif token in CRIT_TOKENS:
                action["crit"] = True
            elif token in MISS_TOKENS:
                action["miss"] = True
            elif token.startswith("状态="):
                action["status"] = token.split("=", 1)[1]
            elif token.startswith("能力="):
                name = token.split("=", 1)[1]
                if name not in STAT_NAMES:
                    raise RecordError(f"第 {lineno} 行：不认识的能力名 {name!r}")
                action["stat_procs"].append(STAT_NAMES[name])
            elif token.startswith("触发="):
                action["procs"].append(token.split("=", 1)[1])
            else:
                raise RecordError(f"第 {lineno} 行：不认识的标记 {token!r}")
        turn["actions"].append(action)
    for side in SIDES:
        if side not in record["teams"]:
            raise RecordError(f"缺少 {side}: 队伍行")
    record["turns"] = [turns[number] for number in sorted(turns)]
    return record


def load_record(path: Path | str) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    return parse_text(text)


def to_text(record: dict) -> str:
    lines = ["# 赛尔号对战记录 v1"]
    for side in SIDES:
        lines.append(f"{side}: {' '.join(str(x) for x in record['teams'][side])}")
    lines.append("")
    for turn in record["turns"]:
        for action in turn["actions"]:
            if action["kind"] == "switch":
                lines.append(f"{turn['turn']} {action['side']} 换 {action['slot']}")
            elif action["kind"] == "replace":
                lines.append(f"{turn['turn']} {action['side']} 替补 {action['slot']}")
            elif action["kind"] == "skip":
                lines.append(f"{turn['turn']} {action['side']} 无法行动")
            elif action["kind"] == "pass":
                lines.append(f"{turn['turn']} {action['side']} 无操作")
            else:
                parts = [str(turn["turn"]), action["side"], action["move"]]
                if action.get("miss"):
                    parts.append("miss")
                else:
                    parts.append(str(action["damage"]) if action.get("damage") is not None else "-")
                if action.get("crit"):
                    parts.append("会心")
                if action.get("status"):
                    parts.append(f"状态={action['status']}")
                parts.extend(f"能力={STAT_LABELS[stat]}" for stat in action.get("stat_procs") or [])
                parts.extend(f"触发={p}" for p in action.get("procs") or [])
                lines.append(" ".join(parts))
        if turn.get("hp"):
            lines.append(f"{turn['turn']} hp " + " ".join(f"{s}={v}" for s, v in sorted(turn["hp"].items())))
    return "\n".join(lines) + "\n"


def from_battle(battle, team_ids: Dict[str, List[str]], *, with_hp: bool = True) -> dict:
    """把引擎对局导出成记录（用于自检：引擎自己打出来的记录必须 100% 通过校验）。"""
    record = {"version": 1, "teams": {s: list(team_ids[s]) for s in SIDES}, "turns": [], "meta": {}}
    for entry in battle.turns:
        turn = _new_turn(entry["turn"])
        for event in entry["events"]:
            kind = event.get("type")
            if kind == "switch":
                turn["actions"].append({"side": event["user"], "kind": "switch", "slot": event["to"]})
            elif kind == "replacement":
                turn["actions"].append({"side": event["user"], "kind": "replace", "slot": event["to"]})
            elif kind == "move":
                status = event.get("status_applied")
                procs = [proc for flag, proc in EVENT_PROCS.items() if event.get(flag)]
                turn["actions"].append({
                    "side": event["user"], "kind": "move", "move": event["move"],
                    "damage": event.get("damage") if event.get("hit", True) else None,
                    "crit": bool(event.get("crit")), "miss": not event.get("hit", True),
                    "status": status, "procs": procs, "stat_procs": list(event.get("stat_procs") or []),
                })
            elif kind == "status_skip":
                turn["actions"].append({"side": event["user"], "kind": "skip"})
            elif kind == "pass":
                turn["actions"].append({"side": event["user"], "kind": "pass"})
        if with_hp:
            for side in SIDES:
                turn["hp"][side] = entry["state_after"][side]["hp"]["current"]
        record["turns"].append(turn)
    return record


__all__ = ["RecordError", "parse_text", "load_record", "to_text", "from_battle"]
