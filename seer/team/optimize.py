# -*- coding: utf-8 -*-
"""P6 阵容优化（局部搜索 + Double Oracle / PSRO 元博弈均衡）。

在严格遵守 100 分组队规则与禁用表（`data/meta/pvp_rules.json`）的前提下：
1. 支持两个候选池：`owned`（你自己的 49 只精灵）或 `meta`（视频 100 常见配置 + 49 只个人精灵）；
2. **两阶段最优应对（Best-Response Local Search）**：
   - 先用 1v1 对位覆盖 + 阵容强度快速初筛单槽替换候选（微秒级）；
   - 再用 6v6 AI 实打（默认 `nn1:data/models/value.npz`，12 进程并行、交换座位）精确评估，保留胜率提升的替换；
   - 自动重排最优首发；
3. **PSRO / Double Oracle 元博弈**：
   - 维护一支合规阵容池（同时覆盖大核队如谱尼/萨格罗斯/菲尼克斯 与 100 分多核队）；
   - 算阵容两两 6v6 胜率矩阵 → 求对称零和纳什均衡 σ → 搜一支针对 σ 的最优应对新阵容加入池子 → 循环；
   - 输出均衡阵容池（含纳什权重、分值、预期胜率），可选直接写入 `data/teams_custom.json` 供对弈页面选用。

    python -m seer.team.optimize --pool owned --rounds 3 --save-prefix "P6均衡"
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from seer.arena.arena import _Pool, play_game
from seer.arena.bots import make_bot
from seer.belief import rules
from seer.belief.library import META_DIR, PET_DIR, species_key
from seer.belief.team_prior import MatchupTable, TABLE_FILE, load_team_prior
from seer.engine.pet import PetProfile, load_pet
from seer.learn.model import DEFAULT_MODEL
from seer.solve.fast_matrix import solve_fast
from seer.team.lead import best_lead_against_pool, reorder_lead

ROOT = Path(__file__).resolve().parents[2]
SAVED_TEAMS = ROOT / "data" / "teams_custom.json"
OUT_DIR = ROOT / "data" / "build"

_WORKER_BOT: Dict[str, object] = {}


def _get_bot(spec: str):
    if spec not in _WORKER_BOT:
        _WORKER_BOT[spec] = make_bot(spec)
    return _WORKER_BOT[spec]


@dataclass(frozen=True)
class CandidateBuild:
    key: str          # "pets:<stem>" 或 "meta:<stem>"（与 server.py 一致，可直接存 teams_custom.json）
    species: str
    name: str
    points: int
    profile: PetProfile
    table_row: Optional[int]


def load_candidate_pool(mode: str = "owned") -> List[CandidateBuild]:
    """加载合法（未禁用）候选配置池：owned = 你的 49 只；meta = 常见配置 + 你的 49 只。"""
    table = MatchupTable.load(TABLE_FILE) if TABLE_FILE.exists() else None
    dirs = [("pets", PET_DIR)] if mode == "owned" else [("meta", META_DIR), ("pets", PET_DIR)]
    out: List[CandidateBuild] = []
    seen_keys = set()
    for source, folder in dirs:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.yaml")):
            profile = load_pet(path)
            if profile.level < 100:
                continue
            sp = species_key(profile)
            if rules.is_banned(sp, profile.name):
                continue
            key = f"{source}:{path.stem}"
            if key in seen_keys:
                continue
            seen_keys.add(key)
            row = table.index.get(path.stem) if table is not None else None
            out.append(
                CandidateBuild(
                    key=key,
                    species=sp,
                    name=profile.name,
                    points=rules.points(sp),
                    profile=profile,
                    table_row=row,
                )
            )
    return out


def is_valid_team(builds: Sequence[CandidateBuild]) -> bool:
    if len(builds) != 6:
        return False
    if len({b.species for b in builds}) != 6:
        return False
    if sum(b.points for b in builds) > rules.cap():
        return False
    return not rules.check_team((b.species, b.name) for b in builds)


def _quick_score(builds: Sequence[CandidateBuild], opp_rows: Sequence[Tuple[List[Optional[int]], float]], matrix: np.ndarray) -> float:
    """微秒级初筛分：我方对对手池每只精灵的最好/次好 1v1 对位覆盖加权和。"""
    my_rows = [b.table_row for b in builds]
    total = 0.0
    for f_rows, weight in opp_rows:
        cov = 0.0
        for fr in f_rows:
            best = 0.0
            second = 0.0
            for mr in my_rows:
                val = 0.5 if (mr is None or fr is None) else float(matrix[mr, fr])
                if val >= best:
                    second = best
                    best = val
                elif val > second:
                    second = val
            cov += 0.65 * best + 0.35 * second
        total += weight * (cov / max(1, len(f_rows)))
    return total


def _match_task(task) -> Tuple[int, float]:
    idx, team_a, team_b, bot_spec, pairs, seed = task
    bot = _get_bot(bot_spec)
    score = 0.0
    for k in range(pairs):
        w1 = play_game(bot, bot, team_a, team_b, seed + k * 2)
        score += 1.0 if w1 == "p1" else (0.5 if w1 == "draw" else 0.0)
        w2 = play_game(bot, bot, team_b, team_a, seed + k * 2 + 1)
        score += 1.0 if w2 == "p2" else (0.5 if w2 == "draw" else 0.0)
    return idx, score / (2 * pairs)


def _single_pair_task(task) -> Tuple[int, int, float]:
    """单对交换座位（2 局）：供大粒度并行（把候选×对手×对数全部打平喂给 12 核）。"""
    cand_idx, opp_idx, team_a, team_b, bot_spec, seed = task
    bot = _get_bot(bot_spec)
    w1 = play_game(bot, bot, team_a, team_b, seed)
    w2 = play_game(bot, bot, team_b, team_a, seed + 1)
    s1 = 1.0 if w1 == "p1" else (0.5 if w1 == "draw" else 0.0)
    s2 = 1.0 if w2 == "p2" else (0.5 if w2 == "draw" else 0.0)
    return cand_idx, opp_idx, 0.5 * (s1 + s2)


def _eval_candidates_batch(
    teams: Sequence[Sequence[CandidateBuild]],
    opponents: Sequence[Tuple[Sequence[CandidateBuild], float]],
    *,
    bot: str,
    pairs_per_opp: int,
    seed: int,
    pool: Optional[_Pool],
) -> List[float]:
    """把多支候选队伍 × 多支对手 × 多对交换座位一次性打平分发到进程池，吃满全部核。"""
    n_c = len(teams)
    n_o = len(opponents)
    opp_profs = [[o.profile for o in opp] for opp, _ in opponents]
    weights = np.array([w for _, w in opponents], dtype=float)
    weights = weights / max(weights.sum(), 1e-12)
    tasks = []
    for ci, team in enumerate(teams):
        profs = [b.profile for b in team]
        for oi, oprof in enumerate(opp_profs):
            for k in range(pairs_per_opp):
                tasks.append((ci, oi, profs, oprof, bot, seed + (ci * n_o + oi) * 100 + k * 2))
    res = pool.map(_single_pair_task, tasks) if pool is not None else [_single_pair_task(t) for t in tasks]
    totals = np.zeros((n_c, n_o), dtype=float)
    for ci, oi, sc in res:
        totals[ci, oi] += sc
    rates = totals / max(1, pairs_per_opp)
    return (rates @ weights).tolist()


def eval_team_vs_pool(
    team: Sequence[CandidateBuild],
    opponents: Sequence[Tuple[Sequence[CandidateBuild], float]],
    *,
    bot: str,
    pairs_per_opp: int,
    seed: int,
    pool: Optional[_Pool],
) -> Tuple[float, List[float]]:
    """用 6v6 实打评估 team 对 opponents 的加权胜率，返回 (加权胜率, 对每支对手的胜率)。"""
    profs = [b.profile for b in team]
    n_o = len(opponents)
    tasks = [
        (0, oi, profs, [o.profile for o in opp], bot, seed + oi * 100 + k * 2)
        for oi, (opp, _) in enumerate(opponents)
        for k in range(pairs_per_opp)
    ]
    res = pool.map(_single_pair_task, tasks) if pool is not None else [_single_pair_task(t) for t in tasks]
    totals = [0.0] * n_o
    for _, oi, sc in res:
        totals[oi] += sc
    rates = [t / max(1, pairs_per_opp) for t in totals]
    weights = np.array([w for _, w in opponents], dtype=float)
    weights = weights / max(weights.sum(), 1e-12)
    return float(np.dot(rates, weights)), rates


def seed_teams(candidates: Sequence[CandidateBuild], rng: random.Random) -> List[Tuple[str, List[CandidateBuild]]]:
    """构造一组多样化合规初始阵容（覆盖大核队与多核均衡队）。"""
    table = MatchupTable.load(TABLE_FILE)
    avg_wr = {
        b.key: (float(table.matrix[b.table_row].mean()) if b.table_row is not None else 0.5)
        for b in candidates
    }
    ranked = sorted(candidates, key=lambda b: -avg_wr[b.key])
    by_species: Dict[str, CandidateBuild] = {}
    for b in ranked:
        by_species.setdefault(b.species, b)
    best_per_sp = list(by_species.values())

    def fill_from(anchor: List[CandidateBuild], prefer_high_pts: bool = True) -> Optional[List[CandidateBuild]]:
        team = list(anchor)
        used = {b.species for b in team}
        spent = sum(b.points for b in team)
        pool_list = list(best_per_sp)
        if not prefer_high_pts:
            rng.shuffle(pool_list)
        for b in pool_list:
            if len(team) == 6:
                break
            if b.species in used or spent + b.points > rules.cap():
                continue
            team.append(b)
            used.add(b.species)
            spent += b.points
        return team if is_valid_team(team) else None

    seeds: List[Tuple[str, List[CandidateBuild]]] = []
    # 1. 大核队（谱尼 95 / 萨格罗斯 80 / 菲尼克斯 70，若池里有）
    for sp, label in (("300", "谱尼大核"), ("125", "萨格罗斯大核"), ("504", "菲尼克斯大核")):
        if sp in by_species:
            t = fill_from([by_species[sp]], prefer_high_pts=True)
            if t:
                seeds.append((label, t))
    # 2. 多核高胜率队（排除 70+ 大核，尽量把 100 分用在中高分多核上）
    mid_top = [b for b in best_per_sp if 15 <= b.points <= 50]
    if len(mid_top) >= 2:
        t = fill_from(mid_top[:2], prefer_high_pts=True)
        if t:
            seeds.append(("多核强攻", t))
    # 3. 补 2 支随机多样化强队
    for k in range(2):
        # 挑一只强力起点再随机补齐
        top_pick = rng.choice(best_per_sp[: min(15, len(best_per_sp))])
        t = fill_from([top_pick], prefer_high_pts=False)
        if t and all({x.species for x in t} != {x.species for x in existing} for _, existing in seeds):
            seeds.append((f"均衡多样{k + 1}", t))
    return seeds


def best_response_team(
    candidates: Sequence[CandidateBuild],
    opponents: Sequence[Tuple[Sequence[CandidateBuild], float]],
    *,
    init_team: Sequence[CandidateBuild],
    bot: str,
    pairs_per_opp: int = 2,
    top_screen: int = 12,
    passes: int = 2,
    seed: int = 0,
    pool: Optional[_Pool] = None,
    log=print,
) -> Tuple[List[CandidateBuild], float]:
    """局部搜索最优应对：逐槽尝试合法替换，先用 1v1 覆盖初筛 top_screen，再 6v6 实打择优。"""
    table = MatchupTable.load(TABLE_FILE)
    opp_rows = [([o.table_row for o in opp], w) for opp, w in opponents]
    team = list(init_team)
    best_wr, _ = eval_team_vs_pool(team, opponents, bot=bot, pairs_per_opp=pairs_per_opp, seed=seed, pool=pool)
    log(f"  [BR起点] {' '.join(b.name for b in team)} ({sum(b.points for b in team)}分)  对均衡胜率 {best_wr:.1%}")

    for p in range(passes):
        improved = False
        for slot in range(6):
            others = [b for i, b in enumerate(team) if i != slot]
            used_sp = {b.species for b in others}
            budget = rules.cap() - sum(b.points for b in others)
            legal = [b for b in candidates if b.species not in used_sp and b.points <= budget and b.key != team[slot].key]
            if not legal:
                continue
            scored = []
            for cand in legal:
                trial = list(team)
                trial[slot] = cand
                scored.append((_quick_score(trial, opp_rows, table.matrix), cand))
            scored.sort(key=lambda kv: -kv[0])
            shortlist = [c for _, c in scored[:top_screen]]
            trials = [team[:slot] + [cand] + team[slot + 1 :] for cand in shortlist]
            # 一次性打平全部候选 × 对手 × 交换对，12 核满载并行
            wrs = _eval_candidates_batch(trials, opponents, bot=bot, pairs_per_opp=pairs_per_opp,
                                         seed=seed + p * 10000 + slot * 1000, pool=pool)
            best_idx = int(np.argmax(wrs))
            if wrs[best_idx] > best_wr + 0.01:
                old_name = team[slot].name
                team[slot] = shortlist[best_idx]
                best_wr = float(wrs[best_idx])
                improved = True
                log(f"    槽{slot + 1} {old_name} → {shortlist[best_idx].name} ({sum(b.points for b in team)}分)  胜率 {best_wr:.1%}")
        if not improved:
            break

    # 优化首发顺序
    opp_profs = [([o.profile for o in opp], w) for opp, w in opponents]
    lead_info = best_lead_against_pool([b.profile for b in team], opp_profs, bot=bot,
                                       games_per_opp=pairs_per_opp, seed=seed + 99999, pool=pool)
    lead_idx = int(lead_info["best_lead_index"])
    if lead_idx != 0:
        team = [team[lead_idx]] + team[:lead_idx] + team[lead_idx + 1 :]
        best_wr = float(lead_info["ranking"][0]["expected_winrate"])
        log(f"    首发调整 → {team[0].name}  胜率 {best_wr:.1%}")
    return team, best_wr


def run_psro(
    mode: str = "owned",
    *,
    rounds: int = 3,
    bot: str = "",
    matrix_pairs: int = 4,
    br_pairs: int = 2,
    top_screen: int = 10,
    workers: int = 12,
    seed: int = 0,
    log=print,
) -> dict:
    """Double Oracle / PSRO 阵容元博弈均衡搜索。"""
    t0 = time.perf_counter()
    bot_spec = bot or (f"nn1:{DEFAULT_MODEL}" if DEFAULT_MODEL.exists() else "search1")
    rng = random.Random(seed)
    candidates = load_candidate_pool(mode)
    log(f"P6 阵容优化（pool={mode}，合规候选 {len(candidates)} 个，bot={bot_spec}）")
    roster = seed_teams(candidates, rng)
    log(f"初始阵容池（{len(roster)} 支）：")
    for name, team in roster:
        log(f"  - {name}: {' '.join(b.name for b in team)} ({sum(b.points for b in team)}分)")

    pool = _Pool(workers) if workers > 1 else None
    try:
        # 计算初始对称胜率矩阵 M[i, j]（打平到单对交换座位，12 核满载）
        k = len(roster)
        mat = np.full((k, k), 0.5, dtype=float)
        tasks = []
        for i in range(k):
            pi = [b.profile for b in roster[i][1]]
            for j in range(i + 1, k):
                pj = [b.profile for b in roster[j][1]]
                for m in range(matrix_pairs):
                    tasks.append((i, j, pi, pj, bot_spec, seed + i * 1000 + j * 100 + m * 2))
        res = pool.map(_single_pair_task, tasks) if pool is not None else [_single_pair_task(t) for t in tasks]
        sums = np.zeros((k, k), dtype=float)
        for i, j, sc in res:
            sums[i, j] += sc
        for i in range(k):
            for j in range(i + 1, k):
                wr = sums[i, j] / max(1, matrix_pairs)
                mat[i, j] = wr
                mat[j, i] = 1.0 - wr

        history = []
        for r in range(1, rounds + 1):
            sol = solve_fast(mat, iterations=500)
            eq = sol.row
            log(f"\n=== PSRO 第 {r}/{rounds} 轮：当前均衡分布 ===")
            active_opps = []
            for idx, (name, team) in enumerate(roster):
                if eq[idx] >= 0.02:
                    log(f"  {eq[idx]:5.1%}  {name} ({sum(b.points for b in team)}分): {' '.join(b.name for b in team)}")
                    active_opps.append((team, float(eq[idx])))
            if not active_opps:
                active_opps = [(roster[0][1], 1.0)]

            # 从当前均衡权重最高的阵容或大核/多核中挑起点搜最优应对
            start_idx = int(np.argmax(eq)) if r % 2 == 1 else rng.randrange(len(roster))
            br_team, br_wr = best_response_team(
                candidates, active_opps, init_team=roster[start_idx][1],
                bot=bot_spec, pairs_per_opp=br_pairs, top_screen=top_screen,
                passes=2, seed=seed + r * 50000, pool=pool, log=log,
            )
            sig = tuple(sorted(b.key for b in br_team))
            dup = any(tuple(sorted(b.key for b in t)) == sig for _, t in roster)
            history.append({"round": r, "br_wr": round(br_wr, 4), "duplicate": dup,
                            "team": [b.name for b in br_team], "points": sum(b.points for b in br_team)})
            if dup:
                log("  最优应对已在池中，提前收敛。")
                break

            # 扩展胜率矩阵（只需算新队对旧池的 1 行，打平并行）
            new_name = f"PSRO_R{r}"
            new_idx = len(roster)
            br_profs = [b.profile for b in br_team]
            tasks = [
                (0, j, br_profs, [b.profile for b in roster[j][1]], bot_spec, seed + new_idx * 1000 + j * 100 + m * 2)
                for j in range(new_idx)
                for m in range(matrix_pairs)
            ]
            res = pool.map(_single_pair_task, tasks) if pool is not None else [_single_pair_task(t) for t in tasks]
            row_sums = [0.0] * new_idx
            for _, j, sc in res:
                row_sums[j] += sc
            new_mat = np.full((new_idx + 1, new_idx + 1), 0.5, dtype=float)
            new_mat[:new_idx, :new_idx] = mat
            for j in range(new_idx):
                wr = row_sums[j] / max(1, matrix_pairs)
                new_mat[new_idx, j] = wr
                new_mat[j, new_idx] = 1.0 - wr
            mat = new_mat
            roster.append((new_name, br_team))

        sol = solve_fast(mat, iterations=800)
        eq = sol.row
    finally:
        if pool is not None:
            pool.close()

    # 按均衡权重排序输出
    order = sorted(range(len(roster)), key=lambda i: (-eq[i], -mat[i].mean()))
    teams_out = []
    for i in order:
        name, team = roster[i]
        teams_out.append({
            "name": name,
            "nash_weight": round(float(eq[i]), 4),
            "avg_winrate": round(float(mat[i].mean()), 4),
            "min_winrate": round(float(mat[i].min()), 4),
            "points": sum(b.points for b in team),
            "lead": team[0].name,
            "members": [b.name for b in team],
            "keys": [b.key for b in team],
        })
    return {
        "pool": mode,
        "bot": bot_spec,
        "seconds": round(time.perf_counter() - t0, 1),
        "exploitability": round(float(sol.exploitability), 4),
        "teams": teams_out,
        "matrix": np.round(mat, 4).tolist(),
        "history": history,
    }


def save_top_to_custom(report: dict, prefix: str, top_n: int = 3) -> List[str]:
    """把均衡权重最高的 top_n 支阵容写入 data/teams_custom.json，对弈页面立即可用。"""
    saved = json.loads(SAVED_TEAMS.read_text(encoding="utf-8")) if SAVED_TEAMS.exists() else {}
    written = []
    for rank, item in enumerate(report["teams"][:top_n], 1):
        label = f"{prefix}{rank}_{item['lead']}({item['points']}分)"
        saved[label] = item["keys"]
        written.append(label)
    SAVED_TEAMS.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P6 阵容与配置 PSRO 元博弈优化")
    parser.add_argument("--pool", default="owned", choices=["owned", "meta"],
                        help="owned = 你的 49 只精灵；meta = 视频常见配置 + 49 只")
    parser.add_argument("--rounds", type=int, default=3, help="PSRO 最优应对迭代轮数")
    parser.add_argument("--bot", default="", help="评估用 bot（默认 nn1:data/models/value.npz）")
    parser.add_argument("--matrix-pairs", type=int, default=4, help="元博弈矩阵每对交换座位对数（2*pairs 局）")
    parser.add_argument("--br-pairs", type=int, default=2, help="局部搜索每候选交换座位对数")
    parser.add_argument("--top-screen", type=int, default=10, help="每槽 1v1 初筛保留候选数")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="", help="输出 JSON 报告路径")
    parser.add_argument("--save-prefix", default="", help="非空时把前 3 支均衡队伍写入 data/teams_custom.json")
    args = parser.parse_args(argv)

    report = run_psro(
        args.pool,
        rounds=args.rounds,
        bot=args.bot,
        matrix_pairs=args.matrix_pairs,
        br_pairs=args.br_pairs,
        top_screen=args.top_screen,
        workers=args.workers,
        seed=args.seed,
    )
    out_path = Path(args.out) if args.out else (OUT_DIR / f"p6_psro_{args.pool}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 均衡阵容池（写入 {out_path}，耗时 {report['seconds']}s）===")
    for item in report["teams"]:
        print(f"  权重 {item['nash_weight']:5.1%} | 均胜 {item['avg_winrate']:5.1%} | 最低 {item['min_winrate']:5.1%} | "
              f"{item['points']:3d}分 | 首发 {item['lead']} | {' '.join(item['members'])}")
    if args.save_prefix:
        names = save_top_to_custom(report, args.save_prefix)
        print(f"已保存到 {SAVED_TEAMS}: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CandidateBuild", "load_candidate_pool", "is_valid_team", "best_response_team", "run_psro", "save_top_to_custom"]
