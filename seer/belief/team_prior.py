# -*- coding: utf-8 -*-
"""阵容层面的先验与推断：对手的 6 只不是独立抽的。

想法（用户 2026-11-29）：已经上了 3 只火系，剩下那只大概率不是火系——4 火的阵容处理不了
2 只以上水系，没人这么配。把它形式化成：

1. **对位表** M[i][j]：配置 i 对配置 j 的 1v1 胜率（引擎贪心决斗蒙特卡洛，`MatchupTable`）；
2. **阵容强度** S(team)：对环境里每只精灵 o，看我方对它的最好应对 best_o 和次好应对 second_o，
   S = Σ_o w_o · ((1-d)·best_o + d·second_o)。同属性堆叠 → 某些对手没人能处理 → S 低；
3. **阵容先验** P(team) ∝ Π usage(s) · exp(β·S(team))：对手倾向于带强阵容（β 越大越“理性”）；
4. **行为似然**：对手每次“换谁/留不留/倒下后派谁”都暴露了替补席——如果它有更好的应对却没用，
   这种阵容假设的概率就下降。模型：带噪声的理性对手，选项打分 = 对我方在场精灵的对位胜率
   （留场加一点不换人的收益），softmax 温度 τ，再混 ε 的均匀噪声；
5. 未登场槽位用 MCMC（每步换掉一个未知槽位的物种）从 P(已知 ∪ 未知) × 行为似然 中抽样。

参数（β、d、τ、换人成本、ε）都是假设，见 docs/mechanics_checklist.md A16。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from seer.belief.library import BuildLibrary, base_stem, species_key
from seer.engine.pet import PetProfile

ROOT = Path(__file__).resolve().parents[2]
TABLE_FILE = ROOT / "data" / "build" / "matchups_meta.json"
PETS_TABLE_FILE = ROOT / "data" / "build" / "matchups_pets.json"


# -- 对位表 ---------------------------------------------------------------

def _duel_task(args) -> Tuple[int, int, float]:
    i, j, pi, pj, games = args
    from seer.sim.duel import duel

    wins = draws = 0
    for seed in range(games):
        first = seed % 2 == 0
        result = duel(pi, pj, seed=seed) if first else duel(pj, pi, seed=seed)
        if result == "draw":
            draws += 1
        elif (result == "p1") == first:
            wins += 1
    return i, j, (wins + 0.5 * draws) / games


@dataclass
class MatchupTable:
    keys: List[str]
    matrix: np.ndarray  # matrix[i, j] = keys[i] 对 keys[j] 的胜率
    index: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {key: i for i, key in enumerate(self.keys)}

    def rate(self, a: str, b: str) -> float:
        return float(self.matrix[self.index[a], self.index[b]])

    @classmethod
    def compute(cls, profiles: Dict[str, PetProfile], games: int = 30, workers: int = 12, log=print) -> "MatchupTable":
        keys = sorted(profiles)
        n = len(keys)
        tasks = [(i, j, profiles[keys[i]], profiles[keys[j]], games) for i in range(n) for j in range(i + 1, n)]
        matrix = np.full((n, n), 0.5)
        if workers > 1:
            from seer.arena.arena import _Pool

            pool = _Pool(workers)
            try:
                results = pool.map(_duel_task, tasks)
            finally:
                pool.close()
        else:
            results = [_duel_task(task) for task in tasks]
        for i, j, rate in results:
            matrix[i, j] = rate
            matrix[j, i] = 1.0 - rate
        log(f"对位表：{n} 个配置，{len(tasks)} 组对位 × {games} 局")
        return cls(keys, matrix)

    def save(self, path: Path = TABLE_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"keys": self.keys, "matrix": np.round(self.matrix, 4).tolist()}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path = TABLE_FILE) -> "MatchupTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(list(data["keys"]), np.array(data["matrix"], dtype=float))


# -- 阵容先验 -------------------------------------------------------------

@dataclass
class Decision:
    """对手的一次可观察的换人决策。"""

    kind: str  # "stay" | "switch" | "replace"
    opponent_active: str  # 我方（观察者）当时在场的配置键
    active_species: Optional[str]  # 对手当时在场的物种（replace 时是刚倒下的）
    chosen: Optional[str]  # 换上/派出的物种
    fainted: Tuple[str, ...]  # 对手当时已倒下的物种


class TeamPrior:
    def __init__(
        self,
        table: MatchupTable,
        library: BuildLibrary,
        *,
        beta: float = 30.0,
        depth: float = 0.3,
        weakness: float = 1.5,
        tau: float = 0.12,
        switch_cost: float = 0.08,
        noise: float = 0.15,
        usage: Optional[Dict[str, float]] = None,
    ):
        self.table = table
        self.library = library
        self.beta, self.depth, self.weakness = beta, depth, weakness
        self.tau, self.switch_cost, self.noise = tau, switch_cost, noise
        # 每个物种取先验最可能的配置作为它在对位表里的代表
        from seer.belief import rules

        self.species: List[str] = []
        rows: List[int] = []
        for species in library.species():
            stem = base_stem(library.most_likely(species).key)
            if rules.is_banned(species, library.most_likely(species).profile.name):
                continue  # 禁用精灵不会出现在对手阵容里
            if stem in table.index:
                self.species.append(species)
                rows.append(table.index[stem])
        self.rows = np.array(rows)
        self.pos = {species: k for k, species in enumerate(self.species)}
        #: 组队分数：6 只合计不能超过上限（看到谱尼 95 分，剩下 5 只合计最多 5 分）
        self.cap = rules.cap()
        self.points = np.array([rules.points(s) for s in self.species])
        self.usage = usage or {}
        self.log_usage = np.array([math.log(max(1e-9, self.usage.get(s, 1.0))) for s in self.species])
        # 环境权重：对手可能遇到的精灵（按使用率）
        weights = np.exp(self.log_usage)
        self.env = weights / weights.sum()
        self.sub = table.matrix[np.ix_(self.rows, self.rows)]  # 物种 × 物种
        self._build_type_model()

    def _build_type_model(self) -> None:
        """属性弱点：环境里各攻击属性的出现权重 w_T，以及每个物种对 T 的弱点(+1)/抵抗(-1)。"""
        from seer.engine.types import effectiveness

        attack: Dict[str, float] = {}
        for k, species in enumerate(self.species):
            moves = [m for m in self.library.most_likely(species).profile.moves if int(m.get("power") or 0) > 0]
            total = sum(int(m["power"]) for m in moves) or 1
            for m in moves:
                if m.get("type") in (None, "", "?"):
                    continue
                attack[m["type"]] = attack.get(m["type"], 0.0) + self.env[k] * int(m["power"]) / total
        self.attack_types = sorted(attack)
        norm = sum(attack.values()) or 1.0
        self.attack_weight = np.array([attack[t] / norm for t in self.attack_types])
        weak = np.zeros((len(self.species), len(self.attack_types)))
        for k, species in enumerate(self.species):
            types = self.library.most_likely(species).profile.types
            for t_index, move_type in enumerate(self.attack_types):
                mult = effectiveness(move_type, types)
                weak[k, t_index] = 1.0 if mult > 1 else (-1.0 if mult < 1 else 0.0)
        self.weak = weak

    def row_of(self, key_or_stem: str) -> Optional[int]:
        stem = base_stem(key_or_stem)
        return self.table.index.get(stem)

    # 阵容强度 = 平均对位 + 应对覆盖 − 属性弱点叠加
    def strength(self, members: Sequence[int]) -> float:
        members = list(members)
        block = self.sub[members]  # k × n
        if block.shape[0] >= 2:
            top2 = np.partition(block, -2, axis=0)[-2:]
            best, second = top2[1], top2[0]
        else:
            best = second = block[0]
        cover = float(((1 - self.depth) * best + self.depth * second) @ self.env)
        average = float(block.mean(axis=0) @ self.env)
        return 0.5 * average + 0.5 * cover - self.weakness * self.shared_weakness(members) / 6

    def shared_weakness(self, members: Sequence[int]) -> float:
        """Σ_T w_T · max(0, 弱 T 的只数 − 抗 T 的只数 − 1)：同一种属性能打穿好几只就扣分。"""
        net = self.weak[list(members)].sum(axis=0)
        return float(np.maximum(0.0, net - 1.0) @ self.attack_weight)

    def log_prior(self, members: Sequence[int]) -> float:
        return self.beta * self.strength(members) + float(self.log_usage[list(members)].sum())

    # 行为似然
    def _choice_logp(self, options: List[int], scores: List[float], chosen_idx: int) -> float:
        arr = np.array(scores) / self.tau
        arr -= arr.max()
        probs = np.exp(arr) / np.exp(arr).sum()
        p = (1 - self.noise) * probs[chosen_idx] + self.noise / len(options)
        return math.log(max(p, 1e-12))

    def log_likelihood(self, members: Sequence[int], decisions: Sequence[Decision]) -> float:
        total = 0.0
        names = {self.species[m]: m for m in members}
        for d in decisions:
            col = self.row_of(d.opponent_active)
            if col is None:
                continue
            alive = [s for s in names if s not in d.fainted and s != d.active_species]
            options: List[str] = list(alive)
            scores = [float(self.table.matrix[self.rows[names[s]], col]) for s in alive]
            if d.kind != "replace" and d.active_species in names:
                options.append("__stay__")
                scores.append(float(self.table.matrix[self.rows[names[d.active_species]], col]) + self.switch_cost)
            target = "__stay__" if d.kind == "stay" else d.chosen
            if target not in options or len(options) < 2:
                continue
            total += self._choice_logp(options, scores, options.index(target))
        return total

    # 采样
    def sample_team(self, rng: random.Random, size: int = 6, steps: int = 400) -> List[str]:
        return self.complete([], size, rng, steps=steps)

    def complete(
        self,
        known: Sequence[str],
        size: int,
        rng: random.Random,
        *,
        decisions: Sequence[Decision] = (),
        steps: int = 200,
    ) -> List[str]:
        """已知物种 `known`，补齐到 `size` 只；返回补上的物种（MCMC 的最后一个状态）。"""
        fixed = [self.pos[s] for s in known if s in self.pos]
        missing = size - len(known)
        if missing <= 0:
            return []
        pool = [k for k in range(len(self.species)) if k not in set(fixed)]
        from seer.belief import rules

        budget = self.cap - sum(rules.points(s) for s in known)
        if budget < 0:
            budget = 10**9  # 已知的就超分了（规则数据过期等）：不再约束
        current = self._initial(pool, missing, budget, rng)

        def score(state):
            members = fixed + state
            value = self.log_prior(members)
            if decisions:
                value += self.log_likelihood(members, decisions)
            return value

        current_score = score(current)
        for _ in range(steps):
            slot = rng.randrange(missing)
            choice = rng.choice(pool)
            if choice in current:
                continue
            proposal = list(current)
            proposal[slot] = choice
            if int(self.points[proposal].sum()) > budget:
                continue
            proposal_score = score(proposal)
            if proposal_score >= current_score or rng.random() < math.exp(proposal_score - current_score):
                current, current_score = proposal, proposal_score
        return [self.species[k] for k in current]


_PRIORS: Dict[str, "TeamPrior"] = {}


def load_team_prior(source: str = "meta", **kwargs) -> "TeamPrior":
    """阵容先验。source="meta"：常见配置库（视频）；"pets"：data/pets 的 49 只（对照/测试用）。
    对位表用 `python -m seer.belief.team_prior --build [--source pets]` 预先算好。"""
    if source in _PRIORS and not kwargs:
        return _PRIORS[source]
    from seer.belief.library import default_library, meta_library

    if source == "meta":
        prior = TeamPrior(MatchupTable.load(TABLE_FILE), meta_library(), **kwargs)
    elif source == "all":
        from seer.belief.library import merged_library

        prior = TeamPrior(MatchupTable.load(TABLE_FILE), merged_library(), **kwargs)
    elif source == "pets":
        prior = TeamPrior(MatchupTable.load(PETS_TABLE_FILE), default_library(), **kwargs)
    else:
        raise ValueError(f"未知 source：{source}")
    if not kwargs:
        _PRIORS[source] = prior
    return prior


def _initial_state(self, pool: List[int], missing: int, budget: int, rng: random.Random) -> List[int]:
    """随机挑一组不超分的初始阵容：先按随机顺序贪心放入，放不下的跳过。"""
    order = list(pool)
    rng.shuffle(order)
    state: List[int] = []
    spent = 0
    for k in order:
        cost = int(self.points[k])
        if spent + cost <= budget:
            state.append(k)
            spent += cost
            if len(state) == missing:
                return state
    # 0 分精灵不够凑满（理论上不会发生）：退回不约束
    return state + [k for k in order if k not in state][: missing - len(state)]


TeamPrior._initial = _initial_state


def profiles_for_table(*libraries: BuildLibrary) -> Dict[str, PetProfile]:
    """每个存档（stem）取基础配置，作为对位表的行。"""
    out: Dict[str, PetProfile] = {}
    for library in libraries:
        for species in library.species():
            for cand in library.candidates(species):
                stem = base_stem(cand.key)
                if cand.key.endswith("/base/base"):
                    out[stem] = cand.profile
    return out


def main(argv=None) -> int:
    import argparse

    from seer.belief.library import default_library, meta_library

    parser = argparse.ArgumentParser(description="计算对位表 / 查看阵容先验")
    parser.add_argument("--build", action="store_true", help="重算对位表")
    parser.add_argument("--source", default="meta", choices=["meta", "pets"])
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--sample", type=int, default=0, help="按阵容先验抽几支队伍看看")
    args = parser.parse_args(argv)
    if args.build:
        if args.source == "meta":
            libraries, path = (meta_library(), default_library()), TABLE_FILE
        else:
            libraries, path = (default_library(),), PETS_TABLE_FILE
        table = MatchupTable.compute(profiles_for_table(*libraries), args.games, args.workers)
        table.save(path)
        print(f"写入 {path}")
    if args.sample:
        prior = load_team_prior(args.source)
        rng = random.Random(0)
        names = {s: prior.library.most_likely(s).profile.name for s in prior.species}
        for _ in range(args.sample):
            team = prior.sample_team(rng)
            members = [prior.pos[s] for s in team]
            print(f"S={prior.strength(members):.3f}  " + " ".join(names[s] for s in team))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MatchupTable", "TeamPrior", "Decision", "profiles_for_table", "load_team_prior", "TABLE_FILE"]
