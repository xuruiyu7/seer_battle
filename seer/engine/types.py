# -*- coding: utf-8 -*-
"""属性克制表。

数据来自 `data/type_chart.json`（16 个属性的经典表）。单属性直接查表；双属性按
**攻略站的“拆分求和再除”规则**（4399《单双属性克制系数计算方法与n属性计算公式猜想》，
https://news.4399.com/gonglue/seer/jingyanxinde/825548.html ）：

1. 单 → 单：查表，系数 ∈ {0, 0.5, 1, 2}；
2. 单 → 双：两个系数如果都是 2 → **4**；有一个是 0 → **和/4**；其他 → **和/2**；
3. 双 → 单：同上（对“技能的两个属性”应用同一规则）；
4. 双 → 双：先用规则 2 算出“技能属性 A 对防守双属性”和“B 对防守双属性”两个系数，
   再取**算术平均**（文章特别提醒：不是四个系数直接相乘）。

和宝可梦式的“逐项相乘”相比，最大的差别是没有 0.25 这一档：双抗最多到 0.5。
`mode="multiply"` 保留作对照（旧实现），默认已改成 `seer`。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence

CHART_PATH = Path(__file__).resolve().parents[2] / "data" / "type_chart.json"


@lru_cache(maxsize=1)
def load_chart(path: str | Path = CHART_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if "single" not in data or "types" not in data:
        raise ValueError("type_chart.json 缺少 types/single")
    return data


def single_multiplier(move_type: str, defender_type: str, chart: Mapping | None = None) -> float:
    """单属性对单属性的倍率；表里没写的按 1.0。"""
    data = chart or load_chart()
    table = data["single"].get(move_type)
    if table is None:
        raise KeyError(f"未知攻击属性：{move_type}")
    return float(table.get(defender_type, 1.0))


def split_type_name(name: str, chart: Mapping | None = None) -> Sequence[str]:
    """把「地面暗影」这类复合属性拆成 ['地面', '暗影']；拆不开原样返回。"""
    data = chart or load_chart()
    names = sorted(data["types"], key=len, reverse=True)
    raw = name.strip()
    parts: List[str] = []
    while raw:
        for candidate in names:
            if raw.startswith(candidate):
                parts.append(candidate)
                raw = raw[len(candidate):]
                break
        else:
            return [name]
    return parts


def _combine(coefficients: Sequence[float]) -> float:
    """攻略站规则：两个 2 → 4；有 0 → 和/4；其他 → 和/2。"""
    if len(coefficients) == 1:
        return float(coefficients[0])
    total = sum(coefficients)
    if all(value == 2 for value in coefficients):
        return 4.0
    if any(value == 0 for value in coefficients):
        return total / 4
    return total / 2


def effectiveness(
    move_type: str,
    defender_types: Iterable[str],
    chart: Mapping | None = None,
    *,
    mode: str = "seer",
) -> float:
    """技能属性对防守方（1-2 个属性）的最终倍率。

    复合技能属性（如「战斗火」）按规则 3/4 处理：先算每个分属性对防守方的系数，再取平均。
    """
    data = chart or load_chart()
    parts = split_type_name(move_type, data)
    types: Sequence[str] = tuple(defender_types)
    if not types:
        raise ValueError("防守方至少要有 1 个属性")
    for t in types:
        if t not in data["types"]:
            raise KeyError(f"未知防守属性：{t}")

    if mode == "multiply":
        result = 1.0
        for part in parts:
            for t in types:
                result *= single_multiplier(part, t, data)
        return result
    if mode != "seer":
        raise ValueError(f"未知双属性模式：{mode}")

    if len(parts) == 1:
        # 规则 1/2：单属性技能（对单属性直接查表，对双属性走 4 / 和÷4 / 和÷2）
        return _combine([single_multiplier(parts[0], t, data) for t in types])
    if len(types) == 1:
        # 规则 3：双属性技能打单属性——对“技能的两个分属性”应用同一套合并规则
        return _combine([single_multiplier(part, types[0], data) for part in parts])
    # 规则 4：双打双——每个分属性先算出对防守双属性的系数，再取平均
    per_part = [_combine([single_multiplier(part, t, data) for t in types]) for part in parts]
    return sum(per_part) / len(per_part)


__all__ = [
    "load_chart",
    "single_multiplier",
    "effectiveness",
    "split_type_name",
    "CHART_PATH",
]
