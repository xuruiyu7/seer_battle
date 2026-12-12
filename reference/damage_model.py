#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
赛尔号（怀旧服）能力值 / 伤害分布参考模型  v0.1
=================================================

定位
----
这是《训练计划》的附录代码，不是最终战斗引擎。它的作用是：

1. 把社区流传的伤害公式写成**可执行、可测试**的形式；
2. 用精确有理数（Fraction）枚举 217..255 共 39 档随机数，
   直接得到伤害的**完整概率分布**，而不是均值或蒙特卡洛；
3. 把"取整顺序 / 暴击倍率 / 本系倍率"等争议点做成显式参数，
   方便 P0 阶段用真实对战日志逐项校准。

公式来源（社区资料，需用日志校准）
----------------------------------
伤害 = [ (Lv*0.4 + 2) * 威力 * 攻击 / 防御 / 50 + 2 ]
       * 属性克制 * 本系(1.5) * 会心(2) * 随机(217..255)/255

Lv=100 时 (Lv*0.4+2)/50 = 42/50 = 0.84。

能力值（100 级，社区主流写法）
------------------------------
HP   = floor(2*种族 + 个体 + 学习力/4) + 110
其他 = floor( (2*种族 + 个体 + 学习力/4 + 5) * 性格修正 )
个体 0..31；学习力单项 0..255、总和 0..510；每 4 点学习力 = 1 点能力。
注意：社区资料对"学习力先整除 4 还是保留分数""个体是否乘 2""性格修正与 +5 的先后"
      存在冲突。P0 用 49 只精灵/294 个实测点校准后确认：
      - 学习力必须保留 1/4 分数、最后统一 floor（先 //4 会让 254/255 的项少 1 点）；
      - 个体按 1:1；
      - 性格修正作用在 (core + 5) 之后。
      详见 data/pets/CALIBRATION.md。

用法
----
    python damage_model.py --power 80 --atk 300 --def 200 --type 2 --stab 1.5 --hp 300
    python -m unittest test_damage_model -v
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from typing import Dict, Iterable, Mapping

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

LEVEL_DEFAULT = 100

# 伤害随机数：社区资料为 217..255，共 39 档，等价于 85.1% .. 100%
ROLL_MIN = 217
ROLL_MAX = 255
ROLLS = tuple(range(ROLL_MIN, ROLL_MAX + 1))
N_ROLLS = len(ROLLS)

# 会心：社区资料为 1/16 概率、2 倍伤害
CRIT_RATE_DEFAULT = Fraction(1, 16)
CRIT_MULT_DEFAULT = 2

# 本系加成
STAB_DEFAULT = Fraction(3, 2)

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
STAT_NAMES_CN = {
    "hp": "体力",
    "atk": "攻击",
    "def": "防御",
    "spa": "特攻",
    "spd": "特防",
    "spe": "速度",
}


# ---------------------------------------------------------------------------
# 能力值
# ---------------------------------------------------------------------------

def calc_stat(
    base: int,
    iv: int = 31,
    ev: int = 0,
    *,
    level: int = LEVEL_DEFAULT,
    nature: float | Fraction = 1.0,
    is_hp: bool = False,
) -> int:
    """计算单项能力值。

    公式（P0 用 49 只精灵 / 294 个观测点校准，见 data/pets/CALIBRATION.md）：

        core = (2*base + iv + ev/4) * level / 100
        体力 = floor(core) + level + 10
        其他 = floor((core + 5) * nature)

    学习力保留 1/4 的分数，最后才 floor；这一点与社区常见的 `ev // 4` 不同，
    但只有保留分数才能解释 254/255 学习力的实测值（先 //4 会少 1 点）。

    Parameters
    ----------
    base : 种族值
    iv   : 个体值 0..31
    ev   : 学习力 0..255（每 4 点折 1 点能力，允许非 4 的倍数）
    level: 等级 1..100
    nature: 性格修正，0.9 / 1.0 / 1.1；体力不受性格影响
    is_hp: 是否为体力项
    """
    if not 0 <= iv <= 31:
        raise ValueError(f"个体值必须在 0..31，收到 {iv}")
    if not 0 <= ev <= 255:
        raise ValueError(f"学习力必须在 0..255，收到 {ev}")
    if not 1 <= level <= 100:
        raise ValueError(f"等级必须在 1..100，收到 {level}")

    core = (Fraction(2 * base + iv) + Fraction(ev, 4)) * Fraction(level, 100)
    if is_hp:
        return floor(core) + level + 10
    nature_f = Fraction(nature).limit_denominator(100)
    return floor((core + 5) * nature_f)


def combat_stats(
    base: Mapping[str, int],
    ivs: Mapping[str, int] | None = None,
    evs: Mapping[str, int] | None = None,
    nature: Mapping[str, float] | None = None,
    *,
    level: int = LEVEL_DEFAULT,
) -> Dict[str, int]:
    """由种族值/个体/学习力/性格得到六项实际能力值。"""
    ivs = ivs or {}
    evs = evs or {}
    nature = nature or {}
    return {
        key: calc_stat(
            base[key],
            ivs.get(key, 31),
            evs.get(key, 0),
            level=level,
            nature=nature.get(key, 1.0),
            is_hp=(key == "hp"),
        )
        for key in STAT_KEYS
    }


# ---------------------------------------------------------------------------
# 能力等级 / 速度
# ---------------------------------------------------------------------------

def stage_multiplier(stage: int) -> Fraction:
    """能力等级 -6..+6 的倍率（宝可梦系通用表，需校准）。"""
    if not -6 <= stage <= 6:
        raise ValueError(f"能力等级必须在 -6..+6，收到 {stage}")
    if stage >= 0:
        return Fraction(2 + stage, 2)
    return Fraction(2, 2 - stage)


def effective_speed(
    speed_stat: int,
    stage: int = 0,
    *,
    paralysis_multiplier: Fraction | float = 1,
) -> int:
    """实际速度 = floor(速度能力值 * 等级倍率 * 麻痹倍率)。"""
    return floor(speed_stat * stage_multiplier(stage) * Fraction(paralysis_multiplier))


def speed_order_probability(
    speed_a: int,
    speed_b: int,
    *,
    priority_a: int = 0,
    priority_b: int = 0,
) -> Fraction:
    """A 先出手的概率。

    先比较先制等级；同先制比较实际速度；同速各 50%。
    这是"同时出招"博弈里最小的一个随机节点。
    """
    if priority_a != priority_b:
        return Fraction(1) if priority_a > priority_b else Fraction(0)
    if speed_a > speed_b:
        return Fraction(1)
    if speed_a < speed_b:
        return Fraction(0)
    return Fraction(1, 2)


# ---------------------------------------------------------------------------
# 伤害
# ---------------------------------------------------------------------------

def damage_base_fraction(
    level: int,
    power: int,
    atk: int,
    df: int,
    *,
    level_term: str = "plus2",
    base_add: int = 2,
) -> Fraction:
    """公式主体的精确值（不取整）。

    赛尔号官方写法：`(等级×0.4+2) × 威力 × 攻击 ÷ 防御 ÷ 50 + 2`，
    中间结果保留小数，最终伤害才向下取整。
    """
    if power <= 0:
        return Fraction(0)
    if atk <= 0 or df <= 0:
        raise ValueError("攻击/防御必须为正数")
    if level_term == "plus2":
        lv = 2 * level // 5 + 2
    elif level_term == "plain":
        lv = 2 * level // 5
    else:
        raise ValueError(f"未知 level_term: {level_term}")
    return Fraction(lv * power * atk, df * 50) + base_add


def damage_base(
    level: int,
    power: int,
    atk: int,
    df: int,
    *,
    level_term: str = "plus2",
    base_add: int = 2,
) -> int:
    """伤害公式的确定性主干（取整版本，仅用于展示/旧接口）。"""
    return floor(
        damage_base_fraction(
            level, power, atk, df, level_term=level_term, base_add=base_add
        )
    )


def _round_value(value: Fraction, rounding: str) -> int:
    """按社区两种写法取整：floor（向下）或 round（四舍五入）。"""
    if rounding == "floor":
        return floor(value)
    if rounding == "round":
        # 四舍五入（half up），不是 Python 的 banker's rounding
        return floor(value + Fraction(1, 2))
    raise ValueError(f"未知 rounding: {rounding}")


def damage_for_roll(
    *,
    level: int = LEVEL_DEFAULT,
    power: int,
    atk: int,
    df: int,
    roll: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_mult: int = 1,
    floor_mode: str = "single",
    rounding: str = "floor",
    level_term: str = "plus2",
    base_add: int = 2,
    global_multiplier: Fraction | float = 1,
) -> int:
    """给定随机数 roll（1..255）与会心倍率，算出这一次的伤害。

    这是 `damage_distribution` 的单点版本，用于让日志记录 `roll` 后可逐步回放。
    两者共用同一套取整逻辑，分布就是所有 roll 的加权计数。
    """
    if not 1 <= roll <= 255:
        raise ValueError(f"roll 必须在 1..255，收到 {roll}")
    type_mult = Fraction(type_mult)
    if power <= 0 or type_mult == 0:
        return 0
    if global_multiplier <= 0:
        raise ValueError("global_multiplier 必须为正")

    base = damage_base_fraction(
        level, power, atk, df, level_term=level_term, base_add=base_add
    )
    # 全局倍率仅作实验开关；官方公式没有这一项（默认 1）
    base = base * Fraction(global_multiplier)

    if floor_mode == "single":
        return _round_value(
            Fraction(base) * type_mult * Fraction(stab) * crit_mult * roll / 255,
            rounding,
        )
    if floor_mode == "nested":
        value = _round_value(Fraction(base) * type_mult, rounding)
        value = _round_value(Fraction(value) * Fraction(stab), rounding)
        value = _round_value(Fraction(value) * crit_mult, rounding)
        return _round_value(Fraction(value) * roll / 255, rounding)
    raise ValueError(f"未知 floor_mode: {floor_mode}")


def damage_distribution(
    *,
    level: int = LEVEL_DEFAULT,
    power: int,
    atk: int,
    df: int,
    type_mult: Fraction | float = 1,
    stab: Fraction | float = 1,
    crit_rate: Fraction | float = CRIT_RATE_DEFAULT,
    crit_mult: int = CRIT_MULT_DEFAULT,
    floor_mode: str = "single",
    rounding: str = "floor",
    level_term: str = "plus2",
    base_add: int = 2,
    global_multiplier: Fraction | float = 1,
) -> Dict[int, Fraction]:
    """返回 {伤害值: 概率} 的完整分布。

    floor_mode:
      - "single": 所有修正乘完后只取一次整（宝可梦现代公式风格）
      - "nested": 克制、本系、会心、随机逐层取整（部分社区写法）
    rounding:
      - "floor": 向下取整
      - "round": 四舍五入（BWiki 手游写法）
    level_term/base_add: 见 damage_base；默认 PC 社区版。
    global_multiplier: 全局伤害倍率；私服若有“双倍伤害”设 2。
    """
    type_mult = Fraction(type_mult)
    stab = Fraction(stab)
    crit_rate = Fraction(crit_rate)
    global_multiplier = Fraction(global_multiplier)

    if power <= 0 or type_mult == 0:
        return {0: Fraction(1)}
    if not 0 <= crit_rate <= 1:
        raise ValueError("暴击率必须在 0..1")
    if global_multiplier <= 0:
        raise ValueError("global_multiplier 必须为正")

    dist: Dict[int, Fraction] = defaultdict(Fraction)
    for crit, branch_p in ((1, 1 - crit_rate), (crit_mult, crit_rate)):
        if branch_p == 0:
            continue
        for roll in ROLLS:
            dmg = damage_for_roll(
                level=level,
                power=power,
                atk=atk,
                df=df,
                roll=roll,
                type_mult=type_mult,
                stab=stab,
                crit_mult=crit,
                floor_mode=floor_mode,
                rounding=rounding,
                level_term=level_term,
                base_add=base_add,
                global_multiplier=global_multiplier,
            )
            dist[dmg] += branch_p / N_ROLLS

    return dict(sorted(dist.items()))


def prob_at_least(dist: Mapping[int, Fraction], threshold: int) -> Fraction:
    """P(伤害 >= threshold)，即斩杀概率。"""
    return sum((p for d, p in dist.items() if d >= threshold), Fraction(0))


def expected_damage(dist: Mapping[int, Fraction]) -> Fraction:
    return sum((d * p for d, p in dist.items()), Fraction(0))


def quantile(dist: Mapping[int, Fraction], q: float | Fraction) -> int:
    """伤害分布的分位数（返回最小 d 使 CDF >= q）。"""
    q = Fraction(q)
    if not 0 < q <= 1:
        raise ValueError("q 必须在 (0, 1]")
    cumulative = Fraction(0)
    for d, p in sorted(dist.items()):
        cumulative += p
        if cumulative >= q:
            return d
    return max(dist)


def convolve(dist: Mapping[int, Fraction], times: int) -> Dict[int, Fraction]:
    """n 次独立同分布伤害的卷积，用于连击技能/多回合累计。"""
    if times < 1:
        raise ValueError("times 必须 >= 1")
    result: Dict[int, Fraction] = {0: Fraction(1)}
    for _ in range(times):
        nxt: Dict[int, Fraction] = defaultdict(Fraction)
        for a, pa in result.items():
            for b, pb in dist.items():
                nxt[a + b] += pa * pb
        result = dict(sorted(nxt.items()))
    return result


@dataclass(frozen=True)
class DamageSummary:
    minimum: int
    maximum: int
    mean: float
    p10: int
    p50: int
    p90: int
    ko_prob: float
    ko_prob_fraction: Fraction


def summarize(dist: Mapping[int, Fraction], target_hp: int) -> DamageSummary:
    """给一个目标血量，汇总分布的关键数字。"""
    if target_hp <= 0:
        raise ValueError("目标血量必须为正")
    ko = prob_at_least(dist, target_hp)
    return DamageSummary(
        minimum=min(dist),
        maximum=max(dist),
        mean=float(expected_damage(dist)),
        p10=quantile(dist, Fraction(1, 10)),
        p50=quantile(dist, Fraction(1, 2)),
        p90=quantile(dist, Fraction(9, 10)),
        ko_prob=float(ko),
        ko_prob_fraction=ko,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_distribution(dist: Mapping[int, Fraction], target_hp: int) -> None:
    summary = summarize(dist, target_hp)
    print("=" * 66)
    print(f"目标血量: {target_hp}")
    print(f"伤害范围: {summary.minimum} .. {summary.maximum}")
    print(f"期望伤害: {summary.mean:.2f}")
    print(f"分位数  : p10={summary.p10}  p50={summary.p50}  p90={summary.p90}")
    print(f"斩杀概率: {summary.ko_prob:.4%}  ({summary.ko_prob_fraction})")
    print("-" * 66)
    print(f"{'伤害':>6}  {'概率':>9}  {'累计':>9}")
    cumulative = Fraction(0)
    for d, p in sorted(dist.items()):
        cumulative += p
        print(f"{d:>6}  {float(p):>8.4%}  {float(cumulative):>8.4%}")
    print("=" * 66)


def main() -> None:
    # Windows 控制台默认可能是 GBK，统一按 UTF-8 输出，避免中文乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    parser = argparse.ArgumentParser(description="赛尔号伤害分布计算器")
    parser.add_argument("--level", type=int, default=100)
    parser.add_argument("--power", type=int, required=True, help="技能威力")
    parser.add_argument("--atk", type=int, required=True, help="攻击或特攻")
    parser.add_argument(
        "--defense", "--def", dest="df", type=int, required=True, help="防御或特防"
    )
    parser.add_argument("--type", type=float, default=1.0, help="属性克制倍率，如 2 / 0.5 / 4")
    parser.add_argument("--stab", type=float, default=1.5, help="本系倍率，非本系填 1")
    parser.add_argument("--hp", type=int, required=True, help="目标当前血量")
    parser.add_argument("--crit-rate", type=float, default=1 / 16)
    parser.add_argument(
        "--floor-mode",
        choices=("single", "nested"),
        default="single",
        help="取整位置：single=最后取一次，nested=逐层取整",
    )
    parser.add_argument(
        "--rounding",
        choices=("floor", "round"),
        default="floor",
        help="取整方式：floor=向下取整，round=四舍五入",
    )
    parser.add_argument(
        "--level-term",
        choices=("plus2", "plain"),
        default="plus2",
        help="等级项：plus2=(Lv*0.4+2)，plain=(Lv*0.4)",
    )
    parser.add_argument(
        "--base-add",
        type=int,
        default=2,
        help="公式末尾加值，默认 2；手游写法可设 0",
    )
    parser.add_argument(
        "--global-multiplier",
        type=float,
        default=1.0,
        help="全局伤害倍率；客户端截图对应双倍伤害时填 2",
    )
    args = parser.parse_args()

    dist = damage_distribution(
        level=args.level,
        power=args.power,
        atk=args.atk,
        df=args.df,
        type_mult=args.type,
        stab=args.stab,
        crit_rate=args.crit_rate,
        floor_mode=args.floor_mode,
        rounding=args.rounding,
        level_term=args.level_term,
        base_add=args.base_add,
        global_multiplier=args.global_multiplier,
    )
    _print_distribution(dist, args.hp)


if __name__ == "__main__":
    main()
