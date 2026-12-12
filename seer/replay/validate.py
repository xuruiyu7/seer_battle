# -*- coding: utf-8 -*-
"""回放校验：把真实对战记录逐回合喂给引擎，检查引擎能否复现。

每回合：
1. 用记录里看到的结果强制随机事件（先后同速、命中、会心、异常是否附加、被动是否触发）；
2. 伤害随机档 / 多段次数 / 随机威力 / 概率倍伤 未知，逐个枚举，找能复现记录伤害的取值
   （多段每段独立取档，在均匀档附近搜索混合档）；找不到就记“伤害不符”并给出引擎可能范围；
3. 出手顺序由引擎按先制/速度决定，与记录不同记“顺序不符”；
4. 记录里没写行动的一方（被控制，或出手前被打倒）：逐个尝试它的技能，取与记录一致的；
5. 回合结束：记录里有血量就比对；伤害不符时把引擎血量校正成记录值继续回放，
   倒下情况对不上则停止（之后的回合无法可靠比对）。

结论只说明“引擎在这些局面下能/不能复现”，双方配置都必须已知（自己的两个号或已知配置的好友）。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from seer.engine.combatant import Combatant
from seer.engine.paths import ROOT
from seer.engine.pet import load_pet
from seer.engine.status import is_control, normalize_status
from seer.sim.battle import Battle
from seer.replay.record import SIDES, load_record

from damage_model import ROLLS

PET_DIR = ROOT / "data" / "pets"
#: 影响伤害、且记录里看不到的概率事件：枚举 True/False
DAMAGE_PROCS = ("damage_multiplier",)


def resolve_pet(ref: str) -> Path:
    path = PET_DIR / f"{ref}.yaml"
    if path.exists():
        return path
    matches = [p for p in sorted(PET_DIR.glob("*.yaml")) if p.stem.split("_")[0].lstrip("0") == str(ref).lstrip("0")]
    if not matches:
        raise FileNotFoundError(f"data/pets 里没有 {ref}")
    if len(matches) > 1:
        raise ValueError(f"{ref} 有多个配置 {[m.stem for m in matches]}，请写文件名")
    return matches[0]


def build_battle(record: dict) -> Battle:
    teams = {side: [Combatant.from_pet(load_pet(resolve_pet(ref))) for ref in record["teams"][side]] for side in SIDES}
    return Battle.pvp(teams["p1"], teams["p2"], seed=0)


@dataclass
class Check:
    turn: int
    kind: str  # damage / order / hp / missing / desync / error
    side: Optional[str] = None
    move: Optional[str] = None
    ok: bool = True
    observed: object = None
    expected: object = None
    note: str = ""


@dataclass
class Report:
    checks: List[Check] = field(default_factory=list)
    turns_replayed: int = 0
    stopped_at: Optional[int] = None

    @property
    def failures(self) -> List[Check]:
        return [c for c in self.checks if not c.ok]

    def summary(self) -> dict:
        by_kind: Dict[str, Dict[str, int]] = {}
        for check in self.checks:
            bucket = by_kind.setdefault(check.kind, {"ok": 0, "fail": 0})
            bucket["ok" if check.ok else "fail"] += 1
        return {"turns_replayed": self.turns_replayed, "stopped_at": self.stopped_at, "by_kind": by_kind}


class TurnOracle:
    """为一个回合提供随机结果：可观察的按记录强制，不可观察的取 `free` 里的赋值。

    free[side] 可含：roll（整数，或多段时每段一个的列表）、hit_count、random_power、damage_multiplier。
    """

    def __init__(self, observed: Dict[str, dict], first: Optional[str], free: Dict[str, dict]):
        self.observed = observed  # side -> move action
        self.first = first
        self.free = free
        self.queries: Dict[str, set] = {side: set() for side in SIDES}
        self.ranges: Dict[str, Dict[str, Tuple[int, int]]] = {side: {} for side in SIDES}
        self.roll_index: Dict[str, int] = {side: 0 for side in SIDES}
        self.crit_index: Dict[str, int] = {side: 0 for side in SIDES}
        self.current: Optional[str] = None

    def __call__(self, kind: str, info: dict):
        if info.get("user"):
            self.current = info["user"]
        side = info.get("user") or self.current
        if side in SIDES:
            self.queries[side].add(kind)
            if kind in ("hit_count", "random_power"):
                self.ranges[side][kind] = (int(info["low"]), int(info["high"]))
        action = self.observed.get(side) or {}
        free = self.free.get(side) or {}
        if kind == "speed_tie_p1_first":
            return None if self.first is None else self.first == "p1"
        if kind == "hit":
            return not action.get("miss", False)
        if kind == "crit":
            if not action.get("crit"):
                return False
            # 多段时“会心”只说明至少一段会心：前 crit_hits 段会心
            limit = free.get("crit_hits")
            index = self.crit_index[side]
            self.crit_index[side] = index + 1
            return True if limit is None else index < limit
        if kind == "roll":
            value = free.get("roll", ROLLS[0])  # 未定的取最低档：尽量不提前打倒对方
            index = self.roll_index[side]
            self.roll_index[side] = index + 1
            if isinstance(value, (list, tuple)):
                return value[min(index, len(value) - 1)]
            return value
        if kind in ("hit_count", "random_power"):
            return free.get(kind, info.get("low"))
        if kind == "status_turns":
            return free.get("status_turns", info.get("high"))
        if kind in DAMAGE_PROCS:
            return bool(free.get(kind, False))
        if kind == "stat_change":
            if info.get("prob", 0) >= 1:
                return None
            wanted = list(action.get("stat_procs") or [])
            return info.get("stat") in wanted
        if kind in ("status", "status_on_miss"):
            wanted = action.get("status")
            if wanted:
                try:
                    return normalize_status(wanted) == normalize_status(str(info.get("status")))
                except KeyError:
                    return True
            return None if info.get("prob", 0) >= 1 else False
        # 其余“X% 触发”：记录里写了 触发=<kind> 才算触发；必定触发的照常
        if kind in (action.get("procs") or []):
            return True
        return None if info.get("prob", 0) >= 1 else False


def _move_events(events: List[dict]) -> List[dict]:
    return [e for e in events if e.get("type") == "move"]


def _acting_order(events: List[dict]) -> List[str]:
    """出手顺序：技能与“无法行动”都算轮到该方（被控制方的位置也影响结果，如被打醒）。"""
    return [e["user"] for e in events if e.get("type") in ("move", "status_skip")]


def _run(battle: Battle, oracle: TurnOracle, actions: Dict[str, dict]) -> List[dict]:
    battle.oracle = oracle
    try:
        return battle.step(actions["p1"], actions["p2"])
    finally:
        battle.oracle = None


def _dealt(events: List[dict], side: str, move: str) -> Optional[int]:
    for event in _move_events(events):
        if event["user"] == side and event.get("move") == move:
            return int(event.get("damage") or 0)
    return None


def _engine_action(line: Optional[dict]):
    if line is None:
        return None
    if line["kind"] == "switch":
        return {"kind": "switch", "slot": line["slot"]}
    if line["kind"] == "pass":
        return {"kind": "pass"}
    return {"kind": "move", "move": line["move"]}


@dataclass
class TurnSolution:
    free: Dict[str, dict]
    checks: List[Check]
    order: List[str]

    @property
    def failures(self) -> int:
        return sum(1 for c in self.checks if not c.ok)


def _side_candidates(probe: TurnOracle, side: str) -> List[dict]:
    """除伤害档以外的不可观察随机项的所有组合。"""
    axes: List[Tuple[str, list]] = []
    for kind in ("hit_count", "random_power"):
        if kind in probe.queries[side] and kind in probe.ranges[side]:
            low, high = probe.ranges[side][kind]
            axes.append((kind, list(range(low, high + 1))))
    for kind in DAMAGE_PROCS:
        if kind in probe.queries[side]:
            axes.append((kind, [False, True]))
    names = [name for name, _ in axes]
    return [dict(zip(names, combo)) for combo in itertools.product(*(values for _, values in axes))] or [{}]


def _search_damage(battle, actions, observed, first, free, side, line, probe) -> Tuple[Dict[int, dict], bool]:
    """枚举该方的随机项，返回 ({可达伤害: 取值}, 是否多段)。"""
    achievable: Dict[int, dict] = {}
    multi = "hit_count" in probe.queries[side] or probe.roll_index.get(side, 0) > 1

    def trial(values: dict) -> Optional[int]:
        oracle = TurnOracle(observed, first, dict(free, **{side: values}))
        dealt = _dealt(_run(battle.clone(), oracle, actions), side, line["move"])
        if dealt is not None:
            achievable.setdefault(dealt, values)
        return dealt

    target = line["damage"]
    bases = _side_candidates(probe, side)
    if multi and line.get("crit"):
        expanded = []
        for base in bases:
            hits = int(base.get("hit_count") or probe.roll_index.get(side, 1) or 1)
            expanded.extend(dict(base, crit_hits=c) for c in range(1, hits + 1))
        bases = expanded
    for base in bases:
        if target in achievable:
            break
        if "roll" not in probe.queries[side]:
            trial(dict(base))
            continue
        uniform = [trial(dict(base, roll=roll)) for roll in ROLLS]
        if target in achievable or not multi:
            continue
        hits = int(base.get("hit_count") or probe.roll_index.get(side, 1) or 1)
        below = [i for i, dealt in enumerate(uniform) if dealt is not None and dealt <= target]
        if not below or hits <= 1:
            continue
        pivot = below[-1]
        window = ROLLS[max(0, pivot - 1): pivot + 3]
        for combo in itertools.combinations_with_replacement(window, hits):
            # 会心段在前：让高档落在会心段/普通段的两种排列都试一下
            for rolls in {combo, combo[::-1]}:
                if trial(dict(base, roll=list(rolls))) == target:
                    break
            if target in achievable:
                break
    return achievable, multi


def _solve_turn(battle, actions, observed, first, move_lines, number) -> TurnSolution:
    probe = TurnOracle(observed, first, {})
    probe_events = _run(battle.clone(), probe, actions)
    order = _acting_order(probe_events)
    checks: List[Check] = []
    if first is not None and len(order) == 2:
        checks.append(Check(number, "order", ok=order[0] == first, observed=first, expected=order[0],
                            note="" if order[0] == first else "引擎判定的先手与记录不同（先制/速度）"))
    free: Dict[str, dict] = {}
    for line in sorted(move_lines, key=lambda l: order.index(l["side"]) if l["side"] in order else 9):
        side = line["side"]
        if line.get("damage") is None or line.get("miss"):
            continue
        # 先出手方的取值已定，重新探测：该方被问到哪些随机项（先手方伤害会影响后手能否出手）
        probe = TurnOracle(observed, first, free)
        _run(battle.clone(), probe, actions)
        achievable, multi = _search_damage(battle, actions, observed, first, free, side, line, probe)
        span = [min(achievable), max(achievable)] if achievable else None
        if line["damage"] in achievable:
            free[side] = achievable[line["damage"]]
            checks.append(Check(number, "damage", side, line["move"], ok=True, observed=line["damage"], expected=span))
            continue
        closest = min(achievable, key=lambda d: abs(d - line["damage"])) if achievable else None
        if closest is not None:
            free[side] = achievable[closest]
        checks.append(Check(
            number, "damage", side, line["move"], ok=False, observed=line["damage"], expected=span,
            note=("多段（已搜索混合档）；" if multi else "")
            + (f"最接近 {closest}" if closest is not None else "引擎里该技能没有出手"),
        ))
    return TurnSolution(free, checks, order)


def _parse_turn(turn: dict, number: int, report: Report):
    lines: Dict[str, Optional[dict]] = {side: None for side in SIDES}
    replaces: Dict[str, int] = {}
    move_lines: List[dict] = []
    acting_order: List[str] = []  # 技能行与“无法行动”行的先后，代表出手顺序
    for action in turn["actions"]:
        if action["kind"] in ("move", "skip"):
            acting_order.append(action["side"])
        if action["kind"] == "replace":
            replaces[action["side"]] = action["slot"]
        elif action["kind"] == "skip":
            continue
        else:
            if lines[action["side"]] is not None:
                report.checks.append(Check(number, "error", action["side"], ok=False, note="同一回合同一方有两条行动"))
            lines[action["side"]] = action
            if action["kind"] == "move":
                move_lines.append(action)
    return lines, replaces, move_lines, acting_order


def validate(record: dict) -> Report:
    """逐回合回放。

    替补规则（怀旧服 PvP）：倒下后的下一回合，倒下方“派谁 + 用什么技能”与对方同时决定。
    记录里的 `替补` 行写在这一回合（推荐）或倒下的那一回合都可以：
    写在倒下回合的，回合结束时核对“确实倒下”后带到下一回合。
    """
    battle = build_battle(record)
    report = Report()
    carry: Dict[str, int] = {}

    def stop(number: int, kind: str, note: str, side: Optional[str] = None, move: Optional[str] = None) -> Report:
        report.checks.append(Check(number, kind, side, move, ok=False, note=note))
        report.stopped_at = number
        return report

    for turn in record["turns"]:
        number = turn["turn"]
        if battle.finished:
            return stop(number, "desync", "引擎里对局已结束，记录还有回合")
        lines, replaces, move_lines, acting_order = _parse_turn(turn, number, report)

        # 本回合需要派替补的一方
        slots: Dict[str, int] = {}
        for side in battle.pending_replacement():
            slot = replaces.pop(side, None) or carry.pop(side, None)
            if slot is None:
                return stop(number, "missing", f"{side} 上回合倒下，但记录里没有替补行", side)
            team = battle.teams[side]
            if not 1 <= slot <= len(team) or team[slot - 1].fainted:
                return stop(number, "error", f"{side} 不能派出第 {slot} 只（不存在或已倒下）", side)
            slots[side] = slot
        early = dict(replaces)  # 写在倒下回合的替补行：回合结束后核对

        fixed: Dict[str, dict] = {}
        silent: List[str] = []
        for side in SIDES:
            line = lines[side]
            if line is not None and line["kind"] != "skip":
                pet = battle._side(side)
                for st in [s for s in pet.active_statuses() if is_control(s)]:
                    # 控制类状态 1–2 回合随机：记录里该方实际已行动，说明持续回合已结束
                    pet.remove_status(st)
            if side in slots:
                if line is None:
                    silent.append(side)
                    continue
                if line["kind"] == "switch":
                    return stop(number, "error", "替补回合不能再主动换人", side)
                move = line.get("move") if line["kind"] == "move" else None
                pet = battle.teams[side][slots[side] - 1]
                if move and pet.move_by_name(move) is None:
                    return stop(number, "error", f"替补上场的 {pet.profile.name} 没有这个技能", side, move)
                fixed[side] = {"kind": "replace", "slot": slots[side], **({"move": move} if move else {})}
                continue
            act = _engine_action(line)
            if act is None:
                silent.append(side)
                continue
            if act["kind"] == "move" and battle._side(side).move_by_name(act["move"]) is None:
                return stop(number, "error", "该精灵没有这个技能", side, act["move"])
            fixed[side] = act
        observed = {line["side"]: line for line in move_lines}
        # 先手方：记录里第一条技能/“无法行动”行。只有一方有技能行时也成立——另一方若先出手
        # 就会有记录；被控制的一方若写了“无法行动”，按它所在位置判断（被打可能解除睡眠）。
        first = acting_order[0] if acting_order else None

        # 记录里没写的一方：被控制跳过，或出手前就被打倒；所选技能不可见。
        # 逐个尝试，取“该方在引擎里也没出手、且伤害全部对上”的那个。
        options: List[Dict[str, dict]] = [dict(fixed)]
        for side in silent:
            legal = battle.legal_actions(side)
            if side in slots:
                legal = [a for a in legal if a.get("slot") == slots[side]]
            else:
                legal = [a for a in legal if a["kind"] == "move"] or legal
            options = [dict(opt, **{side: cand}) for opt in options for cand in legal]
        # 记录里看不出先后（双方都没出手）时，同速的两种结果都试
        firsts = [first] if first is not None else ["p1", "p2"]
        best: Optional[Tuple[int, Dict[str, dict], TurnSolution, Optional[str]]] = None
        for actions, tie_first in itertools.product(options, firsts):
            solution = _solve_turn(battle, actions, observed, tie_first, move_lines, number)
            events = _run(battle.clone(), TurnOracle(observed, tie_first, solution.free), actions)
            acted = {e["user"] for e in _move_events(events)}
            penalty = solution.failures + sum(1 for side in silent if side in acted)
            if best is None or penalty < best[0]:
                best = (penalty, actions, solution, tie_first)
            if penalty == 0:
                break
        _, actions, solution, first = best
        report.checks.extend(solution.checks)
        events = _run(battle, TurnOracle(observed, first, solution.free), actions)
        report.turns_replayed += 1
        acted = {e["user"] for e in _move_events(events)}
        for side in silent:
            if side in acted:
                report.checks.append(Check(number, "missing", side, ok=False, note="记录里该方没有行动，但引擎里它会出手"))

        # 伤害不符时把血量校正为记录值
        for line in move_lines:
            if line.get("damage") is None or line.get("miss"):
                continue
            dealt = _dealt(events, line["side"], line["move"])
            if dealt is not None and dealt != line["damage"]:
                target_side = "p2" if line["side"] == "p1" else "p1"
                target = battle._side(target_side)
                if battle.pending.get(target_side) or target.fainted:
                    return stop(number, "desync", "伤害不符导致倒下与否对不上，停止回放", target_side)
                target.hp = max(1, min(target.max_hp, target.hp + dealt - line["damage"]))
        for side, hp in (turn.get("hp") or {}).items():
            pet = battle._side(side)
            if battle.pending.get(side):
                continue
            ok = pet.hp == hp
            report.checks.append(Check(number, "hp", side, ok=ok, observed=hp, expected=pet.hp))
            if not ok and hp > 0 and not pet.fainted:
                pet.hp = hp
        # 写在倒下回合的替补行：核对确实倒下，带到下一回合
        pending_after = battle.pending_replacement()
        for side, slot in early.items():
            if side not in pending_after:
                return stop(number, "desync", f"记录里 {side} 替补，但引擎里它没有倒下", side)
            carry[side] = slot
    return report


def format_report(report: Report) -> str:
    lines = [json.dumps(report.summary(), ensure_ascii=False)]
    for check in report.failures:
        where = f"T{check.turn} {check.side or ''} {check.move or ''}".strip()
        lines.append(f"[{check.kind}] {where}: 记录={check.observed} 引擎={check.expected} {check.note}")
    if not report.failures:
        lines.append("全部通过")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="用真实对战记录校验引擎")
    parser.add_argument("records", nargs="+", help="记录文件（.txt 文本格式或 .json）")
    args = parser.parse_args(argv)
    total_fail = 0
    for path in args.records:
        report = validate(load_record(path))
        print(f"== {path}")
        print(format_report(report))
        total_fail += len(report.failures)
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
