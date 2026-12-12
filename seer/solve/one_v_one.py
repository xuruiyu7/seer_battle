# -*- coding: utf-8 -*-
"""1v1 精确解：按 HP 状态反向归纳 + 每状态解一个 2×2 矩阵博弈。

模型（P0 v1）
------------
- 双方各 1 只，每回合同时选一个**伤害技能**（属性技/换人/PP 暂不参与）；
- 先制相同时比速度，速度高者先动；同速时按“各 1/2 概率先手”求期望；
- 伤害分布来自 `seer.engine.damage.move_damage`（默认全局 ×2、本系 ×1.5、
  1/16 会心），属性克制倍率固定 1；
- HP 是离散整数状态；因为每回合双方至少造成 1 点伤害，状态按 `h1+h2` 递减，
  所以可以按 `h1+h2` 从小到大做反向归纳，不需要值迭代收敛。

每个状态要求解 2×2 零和矩阵：行 = P1 的攻击技能，列 = P2 的攻击技能，
收益 = P1 的胜率；用闭式解（`_solve_2x2_float`）求值和混合策略。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from seer.engine import load_pet
from seer.engine.damage import move_damage
from seer.engine.types import effectiveness


@dataclass(frozen=True)
class MoveDist:
    """一个伤害技能：{伤害: 概率} 的离散分布（升序）。"""

    name: str
    dist: Tuple[Tuple[int, float], ...]

    @property
    def max_damage(self) -> int:
        return self.dist[-1][0]


@dataclass(frozen=True)
class CombatSpec:
    """参与求解的一方：HP、速度、两个伤害技能。"""

    name: str
    hp: int
    speed: int
    moves: Tuple[MoveDist, MoveDist]

    def __post_init__(self) -> None:
        if len(self.moves) != 2:
            raise ValueError("P0 v1 只支持每个状态 2 个伤害技能")


@dataclass
class SolveResult:
    value: float                      # P1 胜率
    row_strategy: Tuple[float, float]  # P1 两个技能的使用概率
    col_strategy: Tuple[float, float]  # P2 两个技能的使用概率
    states: int
    seconds: float


def _solve_2x2_float(a: float, b: float, c: float, d: float) -> Tuple[float, float, float]:
    """2×2 博弈的（值, 行策略 p, 列策略 q），全用 float，供 DP 高频调用。"""
    lower = max(min(a, b), min(c, d))
    upper = min(max(a, c), max(b, d))
    if lower >= upper - 1e-12:
        value = (lower + upper) / 2
        if min(a, b) >= value - 1e-12:
            p = 1.0
        else:
            p = 0.0
        if max(a, c) <= value + 1e-12:
            q = 1.0
        else:
            q = 0.0
        return value, p, q
    det = a + d - b - c
    if abs(det) < 1e-12:
        value = max(min(a, b), min(c, d))
        return value, 1.0 if min(a, b) >= min(c, d) else 0.0, 1.0
    value = (a * d - b * c) / det
    p = (d - c) / det
    q = (d - b) / det
    return min(max(value, 0.0), 1.0), min(max(p, 0.0), 1.0), min(max(q, 0.0), 1.0)


def solve_matchup(
    p1: CombatSpec,
    p2: CombatSpec,
    *,
    progress: bool = False,
) -> SolveResult:
    started = time.perf_counter()
    h1_max, h2_max = p1.hp, p2.hp
    p1_first = p1.speed > p2.speed
    tie = p1.speed == p2.speed

    # V[h1][h2]：P1 胜率；h1 或 h2 为 0 时是终止状态
    V: List[List[float]] = [[0.0] * (h2_max + 1) for _ in range(h1_max + 1)]
    for h1 in range(1, h1_max + 1):
        V[h1][0] = 1.0

    # 缓存：P2 先手时，P1 用技能 a 收尾的胜率 W[a][x][h2]；x = P1 剩余 HP
    W: List[List[List[Optional[float]]]] = [
        [[None] * (h2_max + 1) for _ in range(h1_max + 1)] for _ in range(2)
    ]
    # 缓存：P1 先手时，P2 用技能 b 收尾的胜率 Z[b][h1][y]；y = P2 剩余 HP
    Z: List[List[List[Optional[float]]]] = [
        [[None] * (h2_max + 1) for _ in range(h1_max + 1)] for _ in range(2)
    ]

    dist_p1 = [move.dist for move in p1.moves]
    dist_p2 = [move.dist for move in p2.moves]

    def w_value(a_idx: int, x: int, h2: int) -> float:
        cached = W[a_idx][x][h2]
        if cached is not None:
            return cached
        acc = 0.0
        for damage, prob in dist_p1[a_idx]:
            if damage >= h2:
                acc += prob
            else:
                acc += prob * V[x][h2 - damage]
        W[a_idx][x][h2] = acc
        return acc

    def z_value(b_idx: int, h1: int, y: int) -> float:
        cached = Z[b_idx][h1][y]
        if cached is not None:
            return cached
        acc = 0.0
        for damage, prob in dist_p2[b_idx]:
            if damage < h1:
                acc += prob * V[h1 - damage][y]
        Z[b_idx][h1][y] = acc
        return acc

    def p1_first_payoff(ai: int, bi: int, h1: int, h2: int) -> float:
        acc = 0.0
        for damage, prob in dist_p1[ai]:
            if damage >= h2:
                acc += prob
            else:
                acc += prob * z_value(bi, h1, h2 - damage)
        return acc

    def p2_first_payoff(ai: int, bi: int, h1: int, h2: int) -> float:
        acc = 0.0
        for damage, prob in dist_p2[bi]:
            if damage < h1:
                acc += prob * w_value(ai, h1 - damage, h2)
        return acc

    def payoff(ai: int, bi: int, h1: int, h2: int) -> float:
        if tie:
            # 同速：一半概率 P1 先手、一半 P2 先手
            return 0.5 * (p1_first_payoff(ai, bi, h1, h2) + p2_first_payoff(ai, bi, h1, h2))
        return p1_first_payoff(ai, bi, h1, h2) if p1_first else p2_first_payoff(ai, bi, h1, h2)

    if progress:
        order = "同速" if tie else ("P1" if p1_first else "P2")
        print(f"DP: {h1_max}x{h2_max} states, {order} 先手")

    states = 0
    for total in range(2, h1_max + h2_max + 1):
        lo = max(1, total - h2_max)
        hi = min(h1_max, total - 1)
        for h1 in range(lo, hi + 1):
            h2 = total - h1
            matrix = [[0.0, 0.0], [0.0, 0.0]]
            for ai in range(2):
                for bi in range(2):
                    matrix[ai][bi] = payoff(ai, bi, h1, h2)
            value, _, _ = _solve_2x2_float(
                matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
            )
            V[h1][h2] = value
            states += 1

    # 初始状态的策略
    matrix = [[0.0, 0.0], [0.0, 0.0]]
    for ai in range(2):
        for bi in range(2):
            matrix[ai][bi] = payoff(ai, bi, h1_max, h2_max)
    value, p, q = _solve_2x2_float(
        matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]
    )
    return SolveResult(
        value=value,
        row_strategy=(p, 1 - p),
        col_strategy=(q, 1 - q),
        states=states,
        seconds=time.perf_counter() - started,
    )


# ---------------------------------------------------------------------------
# 从 PetProfile 构造 CombatSpec
# ---------------------------------------------------------------------------

def _damage_dist(
    attacker,
    defender,
    move: dict,
    *,
    level: int = 100,
    global_multiplier: float = 1,
    type_mode: str = "multiply",
) -> MoveDist:
    category = str(move.get("category") or "physical")
    if category == "special":
        atk, df = attacker.actual_stats["spa"], defender.actual_stats["spd"]
    else:
        atk, df = attacker.actual_stats["atk"], defender.actual_stats["def"]
    move_type = move.get("type")
    stab = 1.5 if move_type in attacker.types else 1.0
    if move_type in (None, "", "?"):
        type_mult = 1.0
    else:
        type_mult = effectiveness(move_type, defender.types, mode=type_mode)
    dist = move_damage(
        power=int(move["power"]),
        atk=atk,
        df=df,
        type_mult=type_mult,
        stab=stab,
        level=level,
        global_multiplier=global_multiplier,
    )
    items = tuple(sorted((int(d), float(p)) for d, p in dist.items()))
    if not items:
        raise ValueError(f"{move.get('name')} 伤害分布为空")
    return MoveDist(name=str(move["name"]), dist=items)


def build_matchup(
    pet1,
    pet2,
    moves1: Optional[Sequence[str]] = None,
    moves2: Optional[Sequence[str]] = None,
    *,
    global_multiplier: float = 1,
    type_mode: str = "multiply",
) -> Tuple[CombatSpec, CombatSpec]:
    """构造双方：技能伤害按**对方**的防御/特防与属性克制结算。"""
    def pick(pet, names):
        if names is not None:
            result = []
            for name in names:
                move = next((m for m in pet.moves if m.get("name") == name), None)
                if move is None:
                    raise ValueError(f"{pet.name} 没有技能 {name}")
                result.append(move)
            return result
        damaging = [m for m in pet.moves if int(m.get("power") or 0) > 0]
        if not damaging:
            raise ValueError(f"{pet.name} 没有伤害技能")
        if len(damaging) == 1:
            # 只有一个伤害技：复制一份，矩阵两行相同，等价于“只能出这一招”
            return [damaging[0], damaging[0]]
        return sorted(damaging, key=lambda m: -int(m["power"]))[:2]

    m1, m2 = pick(pet1, moves1), pick(pet2, moves2)
    spec1 = CombatSpec(
        name=pet1.name,
        hp=int(pet1.actual_stats["hp"]),
        speed=int(pet1.actual_stats["spe"]),
        moves=(
            _damage_dist(pet1, pet2, m1[0], level=pet1.level,
                         global_multiplier=global_multiplier, type_mode=type_mode),
            _damage_dist(pet1, pet2, m1[1], level=pet1.level,
                         global_multiplier=global_multiplier, type_mode=type_mode),
        ),
    )
    spec2 = CombatSpec(
        name=pet2.name,
        hp=int(pet2.actual_stats["hp"]),
        speed=int(pet2.actual_stats["spe"]),
        moves=(
            _damage_dist(pet2, pet1, m2[0], level=pet2.level,
                         global_multiplier=global_multiplier, type_mode=type_mode),
            _damage_dist(pet2, pet1, m2[1], level=pet2.level,
                         global_multiplier=global_multiplier, type_mode=type_mode),
        ),
    )
    return spec1, spec2


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from pathlib import Path

    try:
        import sys

        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="1v1 精确解")
    parser.add_argument("--p1", default="359_布林克克")
    parser.add_argument("--p2", default="306_鲁斯王_a")
    parser.add_argument("--hp1", type=int, default=None)
    parser.add_argument("--hp2", type=int, default=None)
    parser.add_argument("--global-multiplier", type=float, default=1.0,
                        help="全局伤害倍率；PVP 默认 1，传 2 复现客户端计算器截图")
    parser.add_argument("--type-mode", choices=("multiply", "seer"), default="multiply",
                        help="双属性倍率规则：multiply=逐项相乘（默认），seer=攻略站的拆分求和")
    args = parser.parse_args(argv)

    pet1 = load_pet(root / "data" / "pets" / f"{args.p1}.yaml")
    pet2 = load_pet(root / "data" / "pets" / f"{args.p2}.yaml")
    spec1, spec2 = build_matchup(
        pet1, pet2, global_multiplier=args.global_multiplier, type_mode=args.type_mode
    )
    if args.hp1:
        spec1 = CombatSpec(spec1.name, args.hp1, spec1.speed, spec1.moves)
    if args.hp2:
        spec2 = CombatSpec(spec2.name, args.hp2, spec2.speed, spec2.moves)

    print(f"{spec1.name} (HP {spec1.hp}, 速度 {spec1.speed}) vs {spec2.name} (HP {spec2.hp}, 速度 {spec2.speed})")
    print("P1 技能：" + " / ".join(m.name for m in spec1.moves))
    print("P2 技能：" + " / ".join(m.name for m in spec2.moves))
    result = solve_matchup(spec1, spec2, progress=True)
    print(f"P1 胜率 = {result.value:.6f}")
    print(f"P1 策略 = {result.row_strategy}")
    print(f"P2 策略 = {result.col_strategy}")
    print(f"状态数 {result.states}，耗时 {result.seconds:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
