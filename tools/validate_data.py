#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据校验：`data/pets/*.yaml` 与 `data/custom_buffs.json`。

目标是把“数据悄悄写错”挡在训练之前。分两级：

- 错误（error）：结构性问题，必须修，例如缺字段、EV 超 510、技能不是 4 个；
- 警告（warning）：可疑但暂时允许，例如技能类型是 `"?"`、反推种族值与实测对不上。

用法
----
    python tools/validate_data.py            # 全量报告
    python tools/validate_data.py --strict   # 警告也算失败（CI 用）
    python tools/validate_data.py --quiet    # 只打印摘要

退出码：0 = 无错误；1 = 有错误（或 --strict 下有警告）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from fractions import Fraction
from math import floor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibrate_stats import (  # noqa: E402  同目录复用已校准的表
    NATURES,
    STAT_KEYS,
    STAT_CN,
    calc_stat,
    nature_multiplier,
)

GENDERS = {"雄", "雌", "无"}
MOVE_REQUIRED = ("name", "type", "power", "pp", "pp_max")
BUFF_TAGS = {"stat", "move", "passive", "field", "pp", "complex", "other"}


# ---------------------------------------------------------------------------
# 极简 YAML 读取（只覆盖 data/pets/*.yaml 的写法）
# ---------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    quote: Optional[str] = None
    for idx, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return line[:idx]
    return line


def _split_top_level(text: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    quote: Optional[str] = None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _parse_scalar(text: str):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if text == "true":
        return True
    if text == "false":
        return False
    if re.fullmatch(r"-?\d+", text):
        if len(text) > 1 and text.lstrip("-").startswith("0"):
            return text  # 保留 037 这类序号
        return int(text)
    return text


def _parse_flow_map(text: str) -> Dict[str, object]:
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError(f"不是行内映射: {text!r}")
    inner = text[1:-1].strip()
    result: Dict[str, object] = {}
    if not inner:
        return result
    for item in _split_top_level(inner):
        if ":" not in item:
            raise ValueError(f"映射项缺少冒号: {item!r}")
        key, value = item.split(":", 1)
        result[key.strip()] = _parse_scalar(value)
    return result


def _parse_flow_list(text: str) -> List[object]:
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"不是行内列表: {text!r}")
    inner = text[1:-1].strip()
    return [_parse_scalar(item) for item in _split_top_level(inner)] if inner else []


def load_pet_text(text: str) -> Dict[str, object]:
    data: Dict[str, object] = {}
    moves: List[Dict[str, object]] = []
    in_moves = False
    for raw in text.splitlines():
        line = _strip_comment(raw).rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("- "):
            if in_moves:
                moves.append(_parse_flow_map(stripped[2:].strip()))
            continue
        if line[0].isspace() or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key, value = key.strip(), value.strip()
        in_moves = False
        if key == "moves" and not value:
            in_moves = True
            data["moves"] = moves
            continue
        if value.startswith("{"):
            data[key] = _parse_flow_map(value)
        elif value.startswith("["):
            data[key] = _parse_flow_list(value)
        elif value:
            data[key] = _parse_scalar(value)
    data.setdefault("moves", moves)
    return data


def load_pet_file(path: Path) -> Dict[str, object]:
    return load_pet_text(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.notes: List[str] = []
        self.type_unknown_moves = 0

    def error(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_pet(pet: Dict[str, object], report: Report, name: str) -> None:

    for field in ("id", "name", "types", "level", "iv", "nature", "evs", "actual_stats"):
        if field not in pet:
            report.error(name, f"缺少字段 {field}")

    if "types" in pet:
        types = pet["types"]
        if not isinstance(types, list) or not types:
            report.error(name, "types 必须是非空列表")
        elif any(t in ("?", "", None) for t in types):
            report.error(name, f"宠物属性不能是 ?：{types}")

    level = pet.get("level")
    if not _is_int(level) or not 1 <= int(level) <= 100:
        report.error(name, f"level 必须是 1..100 的整数，收到 {level!r}")
        level = 100
    elif int(level) != 100:
        report.note(f"{name}: 等级 {level}（非满级，校准时已按等级项处理）")

    iv = pet.get("iv")
    if not _is_int(iv) or not 0 <= int(iv) <= 31:
        report.error(name, f"iv 必须是 0..31 的整数，收到 {iv!r}")
        iv = 31

    nature = pet.get("nature")
    if nature not in NATURES:
        report.error(name, f"未知性格 {nature!r}（不在 NATURES 表里）")

    if "gender" in pet and pet["gender"] not in GENDERS:
        report.warn(name, f"gender 不在 {sorted(GENDERS)}：{pet['gender']!r}")

    evs = pet.get("evs")
    if not isinstance(evs, dict):
        report.error(name, "evs 必须是行内映射")
        evs = {}
    else:
        for key in STAT_KEYS:
            if key not in evs:
                report.error(name, f"evs 缺少 {key}")
                continue
            value = evs[key]
            if not _is_int(value) or not 0 <= int(value) <= 255:
                report.error(name, f"evs.{key} 必须是 0..255 的整数，收到 {value!r}")
        total = sum(int(v) for k, v in evs.items() if k in STAT_KEYS and _is_int(v))
        if total > 510:
            report.error(name, f"学习力总和 {total} > 510")
        elif total < 510:
            report.note(f"{name}: 学习力总和 {total}（<510，允许但少见）")

    stats = pet.get("actual_stats")
    if not isinstance(stats, dict):
        report.error(name, "actual_stats 必须是行内映射")
        stats = {}
    else:
        for key in STAT_KEYS:
            if key not in stats:
                report.error(name, f"actual_stats 缺少 {key}")
            elif not _is_int(stats[key]) or int(stats[key]) <= 0:
                report.error(name, f"actual_stats.{key} 必须是正整数，收到 {stats[key]!r}")

    moves = pet.get("moves")
    if not isinstance(moves, list) or len(moves) != 4:
        report.error(name, f"技能必须正好 4 个，收到 {len(moves) if isinstance(moves, list) else moves!r}")
        moves = []
    for idx, move in enumerate(moves, 1):
        if not isinstance(move, dict):
            report.error(name, f"第 {idx} 个技能不是映射")
            continue
        for field in MOVE_REQUIRED:
            if field not in move:
                report.error(name, f"第 {idx} 个技能缺少 {field}")
        if "name" in move and not str(move["name"]).strip():
            report.error(name, f"第 {idx} 个技能名字为空")
        power = move.get("power")
        if "power" in move and (not _is_int(power) or int(power) < 0):
            report.error(name, f"第 {idx} 个技能 power 非法：{power!r}")
        pp, pp_max = move.get("pp"), move.get("pp_max")
        if _is_int(pp) and _is_int(pp_max):
            if int(pp_max) <= 0:
                report.error(name, f"第 {idx} 个技能 pp_max 必须 > 0")
            elif not 0 <= int(pp) <= int(pp_max):
                report.error(name, f"第 {idx} 个技能 pp {pp} 不在 0..{pp_max}")
        if move.get("type") in ("?", "", None):
            report.type_unknown_moves += 1

    base = pet.get("base_stats_derived")
    if isinstance(base, dict):
        for key, value in base.items():
            if key not in STAT_KEYS:
                report.error(name, f"base_stats_derived 有未知项 {key}")
            elif not _is_int(value) or not 1 <= int(value) <= 255:
                report.error(name, f"base_stats_derived.{key} 超出 1..255：{value!r}")
        if all(k in base for k in STAT_KEYS) and stats and evs:
            bonus = pet.get("stat_bonus") or {}
            for key in STAT_KEYS:
                expected = calc_stat(
                    int(base[key]),
                    int(iv),
                    int(evs[key]),
                    nature=nature_multiplier(str(nature), key) if key != "hp" else Fraction(1),
                    is_hp=(key == "hp"),
                    ev_mode="exact",
                    level=int(level),
                )
                expected += int(bonus.get(key, 0))
                actual = int(stats.get(key, 0))
                if expected != actual:
                    report.warn(
                        name,
                        f"{STAT_CN[key]}：base {base[key]} + EV{evs[key]} 应得 {expected}，实测 {actual}（差 {actual - expected:+d}）",
                    )
    elif base is not None:
        report.error(name, "base_stats_derived 必须是行内映射")


def duplicate_pet_keys(entries: Sequence[Tuple[str, Dict[str, object]]]) -> List[Tuple[str, str, str]]:
    """返回 [(key, 先出现者, 后出现者)]。key = id|build。"""
    seen: Dict[str, str] = {}
    dups: List[Tuple[str, str, str]] = []
    for name, pet in entries:
        key = f"{pet.get('id')}|{str(pet.get('build', '')).strip()}"
        if key in seen:
            dups.append((key, seen[key], name))
        else:
            seen[key] = name
    return dups


def validate_buffs(data: Dict[str, object], report: Report, name: str, pet_ids: set) -> None:
    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        report.error(name, "rules 必须是非空列表")
        return

    seen: Dict[int, str] = {}
    needs_design = 0
    for idx, rule in enumerate(rules):
        where = f"{name}#{idx}"
        if not isinstance(rule, dict):
            report.error(where, "规则不是对象")
            continue
        rid = rule.get("id")
        if not _is_int(rid):
            report.error(where, f"id 必须是整数，收到 {rid!r}")
            continue
        if rid in seen:
            report.error(where, f"id {rid} 与 {seen[rid]} 重复")
        seen[rid] = where
        for field in ("name", "text"):
            if not str(rule.get(field, "")).strip():
                report.error(where, f"缺少/为空：{field}")
        if not isinstance(rule.get("tags", []), list):
            report.error(where, "tags 必须是列表")
        else:
            unknown = [t for t in rule["tags"] if t not in BUFF_TAGS]
            if unknown:
                report.warn(where, f"未知 tags {unknown}")
        stat_mods = rule.get("stat_mods", {})
        if stat_mods and not isinstance(stat_mods, dict):
            report.error(where, "stat_mods 必须是对象")
        elif isinstance(stat_mods, dict):
            for key, value in stat_mods.items():
                if key not in STAT_KEYS:
                    report.error(where, f"stat_mods 未知项 {key}")
                elif not _is_int(value):
                    report.error(where, f"stat_mods.{key} 必须是整数")
        design = rule.get("needs_design")
        if not isinstance(design, bool):
            report.error(where, "needs_design 必须是布尔值")
        elif design:
            needs_design += 1
            if not str(rule.get("design_notes", "")).strip():
                report.warn(where, f"needs_design=true 但没有 design_notes（{rule.get('name')}）")
        overrides = rule.get("move_overrides", [])
        if overrides and not isinstance(overrides, list):
            report.error(where, "move_overrides 必须是列表")
        elif isinstance(overrides, list):
            for ov in overrides:
                if not isinstance(ov, dict) or not str(ov.get("move", "")).strip():
                    report.error(where, "move_overrides 项缺少 move")
        if int(rid) not in pet_ids:
            report.note(f"{name}: buff {rid} 对应精灵不在 49 张截图里（允许）")

    report.note(f"{name}: {len(rules)} 条规则，{needs_design} 条 needs_design=true")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def validate_equipment(directory: Path, report: Report) -> int:
    """校验 data/equipment/*.yaml（格式、id 重复、空 stats）。返回文件数。"""
    from seer.engine.equipment import load_equipment

    paths = sorted(directory.glob("*.yaml"))
    seen = set()
    for path in paths:
        try:
            item = load_equipment(path)
        except Exception as exc:  # noqa: BLE001 - 解析失败要报出来
            report.error(path.name, f"装备解析失败：{exc}")
            continue
        if item.id in seen:
            report.error(path.name, f"装备 id 重复：{item.id}")
        seen.add(item.id)
        if not item.stats:
            report.warn(path.name, "stats 为空")
    return len(paths)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="校验赛尔号数据包")
    parser.add_argument("--pets", type=Path, default=root / "data" / "pets")
    parser.add_argument("--buffs", type=Path, default=root / "data" / "custom_buffs.json")
    parser.add_argument("--equipment", type=Path, default=root / "data" / "equipment")
    parser.add_argument("--strict", action="store_true", help="警告也视为失败")
    parser.add_argument("--quiet", action="store_true", help="只打印摘要")
    args = parser.parse_args(argv)

    report = Report()
    pet_paths = sorted(args.pets.glob("*.yaml"))
    if not pet_paths:
        print(f"没有找到 YAML：{args.pets}", file=sys.stderr)
        return 2

    pets: List[Dict[str, object]] = []
    entries: List[Tuple[str, Dict[str, object]]] = []
    for path in pet_paths:
        try:
            pet = load_pet_file(path)
        except Exception as exc:  # noqa: BLE001 - 解析失败要报出来
            report.error(path.name, f"YAML 解析失败：{exc}")
            continue
        pets.append(pet)
        entries.append((path.name, pet))
        validate_pet(pet, report, path.name)

    for key, first, second in duplicate_pet_keys(entries):
        report.error(second, f"id+build 与 {first} 重复：{key}")

    pet_ids = {int(p["id"]) for p in pets if _is_int(p.get("id"))}

    buff_ok = False
    if args.buffs.exists():
        try:
            data = json.loads(args.buffs.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.error(args.buffs.name, f"JSON 解析失败：{exc}")
            data = {}
        if isinstance(data, dict):
            validate_buffs(data, report, args.buffs.name, pet_ids)
            buff_ok = True
        else:
            report.error(args.buffs.name, "顶层必须是对象")
    else:
        report.error(str(args.buffs), "文件不存在")
    equipment_count = validate_equipment(args.equipment, report)
    print(f"装备：{equipment_count} 个文件")

    print("=" * 72)
    print(f"宠物：{len(pet_paths)} 个文件；自定义 buff：{'已校验' if buff_ok else '未校验'}")
    print(f"错误 {len(report.errors)}；警告 {len(report.warnings)}；技能类型为 ? 的条数 {report.type_unknown_moves}")
    print("=" * 72)
    if not args.quiet:
        for line in report.errors:
            print(f"[E] {line}")
        for line in report.warnings:
            print(f"[W] {line}")
        for line in report.notes:
            print(f"[i] {line}")
    if report.errors:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
