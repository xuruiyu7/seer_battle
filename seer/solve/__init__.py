"""1v1 精确解工具（P0）。

- `matrix_game`：小矩阵零和博弈的精确解（Fraction）；
- `one_v_one`：按 HP 状态做反向归纳，每状态解一个 2×2 矩阵博弈。
"""

from seer.solve.matrix_game import GameSolution, solve, solve_2x2
from seer.solve.one_v_one import CombatSpec, MoveDist, SolveResult, solve_matchup

__all__ = [
    "GameSolution",
    "CombatSpec",
    "MoveDist",
    "SolveResult",
    "solve",
    "solve_2x2",
    "solve_matchup",
]
