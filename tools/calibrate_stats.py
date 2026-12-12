#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 data/pets/*.yaml 的实测六项反推种族值，并检验能力值公式。

背景
----
参考实现 reference/damage_model.py 的 ``calc_stat`` 用的是 ``ev // 4``（学习力向下取整）。
但用 359 布林克克的实测值反推时，攻击 369 对不上；把 ``ev / 4`` 保留为分数、
最后再向下取整，就能对上。这个脚本把两种写法都跑一遍，用实测数据投票。

用法
----
    python tools/calibrate_stats.py                 # 控制台表格
    python tools/calibrate_stats.py --md            # Markdown 表格（写文档用）
    python tools/calibrate_stats.py --check         # 只报不一致，供 CI/监督轮使用

数据格式见 data/pets/README.md。这里只解析本目录用到的 YAML 子集
（顶层 ``key: value`` + 行内 ``{a: 1, b: 2}``），不依赖 PyYAML。
"""

from __future__ import annotations

import argparse
import re
import sys
from fractions import Fraction
from math import floor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

STAT_KEYS: Tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")
STAT_CN: Dict[str, str] = {
    "hp": "体力",
    "atk": "攻击",
    "def": "防御",
    "spa": "特攻",
    "spd": "特防",
    "spe": "速度",
}

# 赛尔号性格：+10% / -10%。
# 赛尔号的“顽皮”= 宝可梦的 Impish（+防御 / -特攻），不是 Naughty；
# 已由 306_鲁斯王_b 的实测（防御 ×1.10、特攻 ×0.90）反推确认。
NATURES: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "孤独": ("atk", "def"),
    "固执": ("atk", "spa"),
    "调皮": ("atk", "spd"),
    "勇敢": ("atk", "spe"),
    "大胆": ("def", "atk"),
    "顽皮": ("def", "spa"),
    "无虑": ("def", "spd"),
    "悠闲": ("def", "spe"),
    "保守": ("spa", "atk"),
    "稳重": ("spa", "def"),
    "马虎": ("spa", "spd"),
    "冷静": ("spa", "spe"),
    "沉着": ("spd", "atk"),
    "温顺": ("spd", "def"),
    "慎重": ("spd", "spa"),
    "狂妄": ("spd", "spe"),
    "胆小": ("spe", "atk"),
    "急躁": ("spe", "def"),
    "开朗": ("spe", "spa"),
    "天真": ("spe", "spd"),
    "坦率": (None, None),
    "害羞": (None, None),
    "认真": (None, None),
    "浮躁": (None, None),
    "勤奋": (None, None),
}

EV_MODES = ("floor", "exact")  # floor: ev//4；exact: ev/4 保留分数，最后统一取整


# ---------------------------------------------------------------------------
# 极简 YAML 读取（只覆盖 data/pets/*.yaml 的写法）
# ---------------------------------------------------------------------------

def _split_top_level(text: str, sep: str = ",") -> List[str]:
    """按顶层分隔符切分，忽略引号内的分隔符。"""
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
        elif ch == sep:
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
        body = text[1:-1]
        return body.replace('\\"', '"').replace("\\\\", "\\")
    if re.fullmatch(r"-?\d+", text):
        # 保留 037 这类带前导零的编号（精灵序号是 3 位显示）
        if len(text) > 1 and text.lstrip("-").startswith("0"):
            return text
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


def load_pet(path: Path) -> Dict[str, object]:
    """读取一只精灵的 YAML（只取校准需要的字段）。"""
    fields: Dict[str, object] = {"source": path.name}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _strip_comment(raw).rstrip()
        if not line.strip() or line.lstrip().startswith("-"):
            continue
        if not line.startswith(" ") and ":" in line:
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if value.startswith("{"):
                fields[key] = _parse_flow_map(value)
            elif value:
                fields[key] = _parse_scalar(value)
    for required in ("id", "name", "iv", "nature", "evs", "actual_stats"):
        if required not in fields:
            raise ValueError(f"{path.name}: 缺少字段 {required}")
    return fields


# ---------------------------------------------------------------------------
# 公式
# ---------------------------------------------------------------------------

def nature_multiplier(nature: str, key: str) -> Fraction:
    if nature not in NATURES:
        raise KeyError(f"未知性格 {nature}")
    up, down = NATURES[nature]
    if key == up:
        return Fraction(11, 10)
    if key == down:
        return Fraction(9, 10)
    return Fraction(1)


def calc_stat(
    base: int,
    iv: int,
    ev: int,
    *,
    nature: Fraction = Fraction(1),
    is_hp: bool = False,
    ev_mode: str = "exact",
    level: int = 100,
) -> int:
    """单项能力值（支持非 100 级）。ev_mode='exact' 时学习力保留 1/4 分数。"""
    if ev_mode not in EV_MODES:
        raise ValueError(f"未知 ev_mode: {ev_mode}")
    ev_part = Fraction(ev, 4) if ev_mode == "exact" else Fraction(ev // 4)
    core = (Fraction(2 * base + iv) + ev_part) * Fraction(level, 100)
    if is_hp:
        return floor(core) + level + 10
    return floor((core + 5) * nature)


def solve_base(
    actual: int,
    iv: int,
    ev: int,
    *,
    nature: Fraction = Fraction(1),
    is_hp: bool = False,
    ev_mode: str = "exact",
    level: int = 100,
    max_base: int = 255,
) -> List[int]:
    """枚举种族值，返回所有能算出 actual 的取值。"""
    return [
        base
        for base in range(1, max_base + 1)
        if calc_stat(
            base, iv, ev, nature=nature, is_hp=is_hp, ev_mode=ev_mode, level=level
        )
        == actual
    ]


def analyze_pet(pet: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    iv = int(pet["iv"])
    level = int(pet.get("level", 100))
    evs = pet["evs"]
    actual = pet["actual_stats"]
    nature = str(pet["nature"])
    derived = pet.get("base_stats_derived", {}) or {}
    for key in STAT_KEYS:
        ev = int(evs[key])
        obs = int(actual[key])
        mult = nature_multiplier(nature, key) if key != "hp" else Fraction(1)
        solved_exact = solve_base(
            obs, iv, ev, nature=mult, is_hp=(key == "hp"), ev_mode="exact", level=level
        )
        solved_floor = solve_base(
            obs, iv, ev, nature=mult, is_hp=(key == "hp"), ev_mode="floor", level=level
        )
        base = int(derived[key]) if key in derived else (solved_exact[0] if len(solved_exact) == 1 else None)
        rows.append(
            {
                "key": key,
                "ev": ev,
                "actual": obs,
                "base": base,
                "exact_ok": base is not None and calc_stat(
                    base, iv, ev, nature=mult, is_hp=(key == "hp"), ev_mode="exact", level=level
                ) == obs,
                "floor_ok": base is not None and calc_stat(
                    base, iv, ev, nature=mult, is_hp=(key == "hp"), ev_mode="floor", level=level
                ) == obs,
                "exact_candidates": solved_exact,
                "floor_candidates": solved_floor,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def render_markdown(results: Sequence[Tuple[Dict[str, object], List[Dict[str, object]]]]) -> str:
    lines: List[str] = []
    lines.append("| 精灵 | 项目 | 学习力 | 实测 | 反推种族值 | exact-EV | floor-EV |")
    lines.append("|---|---|---|---|---|---|---|")
    for pet, rows in results:
        pid = pet["id"]
        pname = pet["name"]
        build = pet.get("build", "")
        label = f"{pid} {pname}"
        if build:
            label += f"（{build}）"
        for row in rows:
            mark_e = "✅" if row["exact_ok"] else "❌"
            mark_f = "✅" if row["floor_ok"] else "❌"
            base = row["base"] if row["base"] is not None else "?"
            lines.append(
                f"| {label} | {STAT_CN[row['key']]} | {row['ev']} | {row['actual']} | {base} | {mark_e} | {mark_f} |"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    parser = argparse.ArgumentParser(description="反推种族值 / 检验能力值公式")
    parser.add_argument(
        "--pets",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "pets",
        help="精灵 YAML 目录",
    )
    parser.add_argument("--md", action="store_true", help="输出 Markdown 表格")
    parser.add_argument("--check", action="store_true", help="只报告不匹配项，有不匹配则退出码 1")
    args = parser.parse_args(argv)

    paths = sorted(p for p in args.pets.glob("*.yaml"))
    if not paths:
        print(f"没有找到 YAML：{args.pets}", file=sys.stderr)
        return 2

    results: List[Tuple[Dict[str, object], List[Dict[str, object]]]] = []
    for path in paths:
        pet = load_pet(path)
        results.append((pet, analyze_pet(pet)))

    if args.md:
        print(render_markdown(results))
        return 0

    n_exact = n_floor = n_total = 0
    mismatches: List[str] = []
    for pet, rows in results:
        print(
            f"== {pet['id']} {pet['name']}  ({pet.get('build', '-')})  "
            f"等级 {pet.get('level', 100)}  个体 {pet['iv']}  性格 {pet['nature']}"
        )
        for row in rows:
            n_total += 1
            n_exact += row["exact_ok"]
            n_floor += row["floor_ok"]
            base = row["base"] if row["base"] is not None else "?"
            flag_e = "exact✅" if row["exact_ok"] else "exact❌"
            flag_f = "floor✅" if row["floor_ok"] else "floor❌"
            print(
                f"  {STAT_CN[row['key']]}  EV{row['ev']:>3}  实测 {row['actual']:>3}  种族 {base!s:>3}  {flag_e}  {flag_f}"
            )
            if not row["exact_ok"]:
                mismatches.append(
                    f"{pet['id']} {pet['name']} {STAT_CN[row['key']]}: 实测 {row['actual']}，"
                    f"exact 候选 {row['exact_candidates'] or '无'}，floor 候选 {row['floor_candidates'] or '无'}"
                )
        print()

    print(f"exact-EV 命中 {n_exact}/{n_total}；floor-EV 命中 {n_floor}/{n_total}")
    if mismatches:
        print("不匹配项：")
        for item in mismatches:
            print("  -", item)
    if args.check and mismatches:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
