# -*- coding: utf-8 -*-
"""自对弈产生训练数据：每回合记录双方视角的特征，终局后标上胜负。

对局策略（每次决策随机选一种，保证数据里各种打法都有）：
- explore：随机合法动作；
- setup：有“提升自身能力”的属性技就用（让数据里出现强化推队的局面，AI 平时很少主动强化）；
- 其余：底座搜索 bot（默认 search1；迭代后可换成带网络的搜索）按其混合策略抽样。

除了终局胜负（y），每个样本还会记录**当回合搜索给出的局面估值**（v，[-1, 1]，自己视角）：
搜索算过的回合才有值，随机/强化分支记 NaN。v 可以当训练目标用（见 model.make_target）。

    python -m seer.learn.selfplay --games 4000 --out data/learn/r0.npz --workers 12
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_BOT = {}


def _is_setup(move: dict) -> bool:
    from seer.engine.effects import parse_effect

    if int(move.get("power") or 0) > 0:
        return False
    spec = parse_effect(str(move.get("effect") or ""))
    return any(c.get("target") == "self" and int(c.get("delta", 0)) > 0 for c in spec.get("stat", []))


def choose(battle, side: str, rng: random.Random, base: str, explore: float, setup: float):
    """返回 (动作, 搜索估值, 搜索决策信息)。未走搜索（随机/强化分支）时估值=NaN、决策=None。"""
    legal = battle.legal_actions(side)
    roll = rng.random()
    if roll < explore:
        return rng.choice(legal), float("nan"), None
    if roll < explore + setup:
        pet = battle._side(side)
        boosts = [a for a in legal if a.get("kind") == "move" and _is_setup(pet.move_by_name(a["move"]) or {})]
        if boosts:
            return rng.choice(boosts), float("nan"), None
    if base not in _BOT:
        from seer.arena.bots import make_bot

        _BOT[base] = make_bot(base)
    bot = _BOT[base]
    action = bot(battle, side, rng)
    last = getattr(bot, "last", None)
    value = float(last["value"]) if isinstance(last, dict) and "value" in last else float("nan")
    return action, value, last if isinstance(last, dict) else None


def action_slot(battle, side: str, action: dict) -> int:
    """动作在 9 维策略头中的下标（0..3 为技能，4..8 为替补席顺序，与 features3._bench_block 对齐）。"""
    kind = action.get("kind")
    if kind == "move":
        names = [m["name"] for m in battle._side(side).moves]
        return names.index(action["move"]) if action.get("move") in names else -1
    if kind == "switch":
        active = battle.active[side]
        bench = [i + 1 for i in range(len(battle.teams[side])) if i != active]
        slot = int(action.get("slot") or 0)
        return (4 + bench.index(slot)) if slot in bench else -1
    return -1


def replace_slot(battle, side: str, action: dict) -> int:
    """替补选人动作在 5 维替补槽中的下标（0..4，与 features3/features6 替补席顺序一致）。"""
    if action.get("kind") != "replace":
        return -1
    active = battle.active[side]
    bench = [i + 1 for i in range(len(battle.teams[side])) if i != active]
    slot = int(action.get("slot") or 0)
    return bench.index(slot) if slot in bench else -1


def _policy_target(battle, side: str, legal, last):
    """把搜索的混合策略换算成 9 维策略标签（4 技能 + 5 替补）和合法掩码。"""
    size = 4 + 5
    prob = np.zeros(size, dtype=np.float32)
    mask = np.zeros(size, dtype=np.uint8)
    for action in legal:
        idx = action_slot(battle, side, action)
        if idx >= 0:
            mask[idx] = 1
    if not last:
        return prob, mask
    for action, weight in zip(last.get("actions") or [], last.get("strategy") or []):
        idx = action_slot(battle, side, action)
        if idx >= 0:
            prob[idx] += float(weight)
    return prob, mask


def _replace_target(battle, side: str, legal, last):
    """把 pending 替补回合的搜索混合策略按 5 个替补槽聚合成替补选人分布和掩码。"""
    size = 5
    prob = np.zeros(size, dtype=np.float32)
    mask = np.zeros(size, dtype=np.uint8)
    if not battle.pending.get(side):
        return prob, mask
    for action in legal:
        idx = replace_slot(battle, side, action)
        if idx >= 0:
            mask[idx] = 1
    if not last:
        return prob, mask
    for action, weight in zip(last.get("actions") or [], last.get("strategy") or []):
        idx = replace_slot(battle, side, action)
        if idx >= 0:
            prob[idx] += float(weight)
    return prob, mask


def _play_one_full(task):
    team1, team2, seed, base, explore, setup = task[:6]
    version = task[6] if len(task) > 6 else "v1"
    if version == "v6e":
        from seer.learn.features6 import features_v6e as features
    elif version == "v5p":
        from seer.learn.features5 import features_v5p as features
    elif version == "v5":
        from seer.learn.features5 import features
    elif version == "v4p":
        from seer.learn.features3 import features_v4p as features
    elif version == "v4":
        from seer.learn.features4 import features
    elif version == "v3":
        from seer.learn.features3 import features
    elif version == "v2":
        from seer.learn.features2 import features
    else:
        from seer.learn.features import features
    from seer.sim.battle import Battle

    rng = random.Random(seed)
    battle = Battle.pvp(team1, team2, seed=seed)
    rows: List[np.ndarray] = []
    sides: List[str] = []
    values: List[float] = []
    policies: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    rpolicies: List[np.ndarray] = []
    rmasks: List[np.ndarray] = []
    while not battle.finished:
        deciding = battle.decision_sides()
        pair = {}
        for side in ("p1", "p2"):
            rows.append(features(battle, side))
            sides.append(side)
            if side in deciding:
                legal = battle.legal_actions(side)
                action, value, last = choose(battle, side, rng, base, explore, setup)
                pair[side] = action
                values.append(value)
                prob, mask = _policy_target(battle, side, legal, last)
                if last is None or prob.sum() <= 0:
                    mask[:] = 0
                policies.append(prob)
                masks.append(mask)
                rprob, rmask = _replace_target(battle, side, legal, last)
                if last is None or rprob.sum() <= 0:
                    rmask[:] = 0
                rpolicies.append(rprob)
                rmasks.append(rmask)
            else:
                values.append(float("nan"))
                policies.append(np.zeros(9, dtype=np.float32))
                masks.append(np.zeros(9, dtype=np.uint8))
                rpolicies.append(np.zeros(5, dtype=np.float32))
                rmasks.append(np.zeros(5, dtype=np.uint8))
        battle.apply(pair)
    winner = (battle.result or {}).get("winner", "draw")
    labels = np.array([0.5 if winner == "draw" else (1.0 if s == winner else 0.0) for s in sides], dtype=np.float32)
    return (np.stack(rows), labels, np.asarray(values, dtype=np.float32),
            np.stack(policies), np.stack(masks), np.stack(rpolicies), np.stack(rmasks), battle.turn)


def play_one(task) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """一局：返回 (特征 [2N, F], 标签 [2N], 搜索估值 [2N], 策略 [2N, 9], 掩码 [2N, 9], 回合数)。"""
    x, y, v, pol, mask, _, _, turns = _play_one_full(task)
    return x, y, v, pol, mask, turns


def _load_custom_teams() -> List[list]:
    """优先加载 data/teams_league.json 多流派阵容库（若不存在则回退 data/teams_custom.json）。"""
    import json
    from seer.play.server import SAVED_TEAMS, load_profile

    league = ROOT / "data" / "teams_league.json"
    path = league if league.exists() else SAVED_TEAMS
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    teams: List[list] = []
    for keys in raw.values():
        if not isinstance(keys, list) or not keys:
            continue
        try:
            teams.append([load_profile(k) for k in keys])
        except Exception:
            continue
    return teams


def generate(games: int, seed: int = 0, base: str = "search1", explore: float = 0.15, setup: float = 0.1,
             workers: int = 12, log=print, version: str = "v1", custom_ratio: float = 0.0,
             include_replace: bool = False):
    from seer.arena.arena import _Pool, meta_team_pairs

    pairs = meta_team_pairs(games, seed)
    if custom_ratio > 0.0:
        custom_teams = _load_custom_teams()
        if custom_teams:
            rng = random.Random(30_000 + seed)
            n_custom = min(games, max(0, round(games * custom_ratio)))

            def _pick_custom():
                t = list(rng.choice(custom_teams))
                if rng.random() < 0.30 and len(t) > 1:
                    rng.shuffle(t)
                return t

            for i in range(n_custom):
                meta_a, meta_b = pairs[i]
                roll = rng.random()
                if roll < 0.40:
                    pairs[i] = (_pick_custom(), meta_b)
                elif roll < 0.80:
                    pairs[i] = (meta_a, _pick_custom())
                else:
                    pairs[i] = (_pick_custom(), _pick_custom())
            rng.shuffle(pairs)
    tasks = [(t1, t2, seed * 100_000 + i, base, explore, setup, version) for i, (t1, t2) in enumerate(pairs)]
    start = time.perf_counter()
    pool = _Pool(workers) if workers > 1 else None
    xs, ys, vs, ps, ms, rps, rms, gids = [], [], [], [], [], [], [], []
    fn = _play_one_full if include_replace else play_one
    try:
        chunk = 240
        for begin in range(0, len(tasks), chunk):
            part = tasks[begin:begin + chunk]
            results = pool.map(fn, part) if pool else [fn(t) for t in part]
            for offset, res in enumerate(results):
                if include_replace:
                    x, y, v, pol, mask, rpol, rmask, _ = res
                    rps.append(rpol)
                    rms.append(rmask)
                else:
                    x, y, v, pol, mask, _ = res
                xs.append(x)
                ys.append(y)
                vs.append(v)
                ps.append(pol)
                ms.append(mask)
                gids.append(np.full(len(y), begin + offset, dtype=np.int32))
            log(f"  {begin + len(part)}/{len(tasks)} 局，{sum(len(y) for y in ys)} 个样本，{time.perf_counter() - start:.0f}s")
    finally:
        if pool:
            pool.close()
    if include_replace:
        return (np.concatenate(xs), np.concatenate(ys), np.concatenate(vs),
                np.concatenate(ps), np.concatenate(ms),
                np.concatenate(rps), np.concatenate(rms), np.concatenate(gids))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(vs),
            np.concatenate(ps), np.concatenate(ms), np.concatenate(gids))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="自对弈产生估值网络训练数据")
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default="search1")
    parser.add_argument("--explore", type=float, default=0.15)
    parser.add_argument("--setup", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default=str(ROOT / "data" / "learn" / "r0.npz"))
    parser.add_argument("--features", default="v1", choices=["v1", "v2", "v3", "v4", "v4p", "v5", "v5p", "v6e"])
    parser.add_argument("--custom-ratio", type=float, default=0.0, help="混入玩家自建套路队的对局比例")
    args = parser.parse_args(argv)
    x, y, v, pol, mask, g = generate(args.games, args.seed, args.base, args.explore, args.setup,
                                     args.workers, version=args.features, custom_ratio=args.custom_ratio)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=x.astype(np.float16), y=y, v=v, p=pol, pmask=mask, game=g, base=args.base)
    covered = float(np.mean(np.isfinite(v)))
    print(f"写入 {out}：{len(y)} 个样本，{int(g.max()) + 1} 局，搜索估值覆盖 {covered:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
