# -*- coding: utf-8 -*-
"""v7 统一双头 AlphaZero 连续迭代主循环（基于怀旧服全对齐规则 + 189 维 v5p 特征 + 玩家套路队混编）。

每轮流程：
1. 用当前最强教师（初轮 duct:policy_v2.npz，晋升后切换为 duct:dual_v7_r*.npz）按最新规则产自博弈数据（混入 25% 自建套路队）；
2. 用最近 keep 批数据（滚动窗口）训练 189 维 192-96 双头网络（含 dropout + L2 + 余弦退火）；
3. 跑 400 局（200 对）duct600 门槛评测对抗当前冠军（初始为 duct600:value_v6_r7.npz）；
4. 胜率 > 50% 即原子晋升为 data/models/dual_v7.npz 与 data/models/value.npz，并记录 T14/T15 推队局面诊断胜率。

    python -u -m seer.learn.iterate_v7 --rounds 10 --seed-games 3000 --games 2400 --pairs 200 --workers 12 --keep 8
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEARN = ROOT / "data" / "learn" / "v7"
MODELS = ROOT / "data" / "models"
LOG = LEARN / "iterations.json"
SAMPLE_RECORD = ROOT / "data" / "records" / "human" / "20261212_114956_89954.json"


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _atomic_savez(out: Path, **arrays) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out)


def _state() -> dict:
    history = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    base_champ = MODELS / "value_v6_r7.npz"
    if not base_champ.exists() and (MODELS / "value.npz").exists():
        _atomic_copy(MODELS / "value.npz", base_champ)
    champion = f"duct600:{base_champ}"
    teacher = f"duct:{MODELS / 'policy_v2.npz'}"
    for entry in history:
        if entry.get("promoted"):
            champion = entry["candidate"]
            teacher = "duct:" + champion.split(":", 1)[1]
    return {"round": len(history), "champion": champion, "teacher": teacher, "history": history}


def _save_history(history: List[dict]) -> None:
    LEARN.mkdir(parents=True, exist_ok=True)
    tmp = LOG.with_name(f"{LOG.name}.tmp")
    tmp.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, LOG)


def _t14_diag(model_path: Path) -> Dict[str, Optional[float]]:
    """跟踪“+3攻/+1速 超级果然多 2v5”在 T14 与 T15（对面待替补）上的价值头胜率变化。"""
    if not SAMPLE_RECORD.exists():
        return {"t14_win": None, "t15_win": None}
    try:
        from seer.engine.pet import PetProfile
        from seer.learn.evaluator import nn_evaluator
        from seer.sim.battle import Battle

        rec = json.loads(SAMPLE_RECORD.read_text(encoding="utf-8"))
        p1 = [PetProfile(**d) for d in rec["my_team_profiles"]]
        p2 = [PetProfile(**d) for d in rec["ai_team_profiles"]]
        b = Battle.pvp(p1, p2, seed=rec["seed"])
        ev = nn_evaluator(str(model_path))
        res: Dict[str, Optional[float]] = {"t14_win": None, "t15_win": None}
        for step in rec["turns"]:
            t = step["turn"]
            if t == 14:
                res["t14_win"] = round((float(ev(b, "p1")) + 1.0) / 2.0, 4)
            elif t == 15:
                res["t15_win"] = round((float(ev(b, "p1")) + 1.0) / 2.0, 4)
                break
            b.step(step["actions"]["p1"], step["actions"]["p2"])
        return res
    except Exception:
        return {"t14_win": None, "t15_win": None}


def run(
    rounds: int = 10,
    seed_games: int = 3000,
    games: int = 2400,
    pairs: int = 200,
    workers: int = 12,
    keep: int = 8,
    hidden: Tuple[int, ...] = (192, 96),
    epochs: int = 35,
    lr: float = 8e-4,
    l2: float = 3e-4,
    dropout: float = 0.12,
    custom_ratio: float = 0.25,
    explore: float = 0.10,
    setup: float = 0.06,
    gate_margin: float = 0.005,
    until: Optional[str] = None,
) -> None:
    from seer.arena.arena import _Pool, meta_team_pairs, run_pair, wilson
    from seer.learn.model2 import train as train_both
    from seer.learn.selfplay import generate

    LEARN.mkdir(parents=True, exist_ok=True)
    until_dt = datetime.strptime(until, "%Y-%m-%d %H:%M") if until else None

    def log(msg: str) -> None:
        print(msg, flush=True)

    for _ in range(rounds):
        if until_dt is not None and datetime.now() >= until_dt:
            log(f"已到达截止时间 {until}，本轮不再启动，正常结束迭代。")
            break
        st = _state()
        r = st["round"]
        t0 = time.perf_counter()
        data_file = LEARN / f"r{r}.npz"
        n_gen = seed_games if r == 0 else games
        log(f"\n================ v7 Round {r} ================")
        log(f"当前冠军: {st['champion']} | 产数据教师: {st['teacher']}")

        if data_file.exists():
            log(f"复用已有数据: {data_file.name}")
        else:
            t_gen = time.perf_counter()
            log(f"1) 生成 {n_gen} 局 v5p (189d) 自博弈数据 (custom_ratio={custom_ratio:.0%}) -> {data_file.name}")
            x, y, v, pol, mask, g = generate(
                n_gen,
                seed=7000 + r * 17,
                base=st["teacher"],
                explore=explore,
                setup=setup,
                workers=workers,
                log=log,
                version="v5p",
                custom_ratio=custom_ratio,
            )
            _atomic_savez(data_file, x=x.astype(np.float16), y=y, v=v, p=pol, pmask=mask, game=g, base=st["teacher"])
            log(f"   数据保存完成: {len(y)} 样本, {time.perf_counter() - t_gen:.1f}s")

        all_data = sorted((str(p) for p in LEARN.glob("r*.npz")), key=lambda p: int(Path(p).stem[1:]))
        train_data = all_data[-keep:]
        model_out = MODELS / f"dual_v7_r{r}.npz"
        log(f"2) 训练统一双头网络 {hidden} (dropout={dropout}, l2={l2}, 数据窗口={len(train_data)} 批) -> {model_out.name}")
        report = train_both(
            train_data,
            model_out,
            hidden=hidden,
            epochs=epochs,
            batch=512,
            lr=lr,
            l2=l2,
            seed=700 + r,
            policy_weight=1.0,
            heads="both",
            dropout=dropout,
            log=log,
        )

        diag = _t14_diag(model_out)
        if diag["t14_win"] is not None:
            log(f"   T14/T15 推队局面估值: T14={diag['t14_win']:.1%}  T15(待替补)={diag['t15_win']:.1%}")

        candidate = f"duct600:{model_out}"
        log(f"3) 门槛评测 {pairs * 2} 局: {candidate} vs {st['champion']}")
        pool = _Pool(workers)
        try:
            result = run_pair(candidate, st["champion"], meta_team_pairs(pairs, 9000 + r), seed=9000 + r, pool=pool)
        finally:
            pool.close()
        lo, hi = wilson(result.wins + 0.5 * result.draws, result.games)
        threshold = 0.50 + gate_margin
        promoted = result.games >= pairs * 2 and result.score > threshold
        log(
            f"   结果: {result.wins}W-{result.losses}L-{result.draws}D "
            f"胜率 {result.score:.2%} [{lo:.1%}, {hi:.1%}] (门槛 >{threshold:.1%}) -> "
            f"{'晋升为新默认模型!' if promoted else '未达晋升门槛，保持当前冠军'}"
        )
        if promoted:
            _atomic_copy(model_out, MODELS / "dual_v7.npz")
            _atomic_copy(model_out, MODELS / "value.npz")

        history = st["history"]
        history.append(
            {
                "round": r,
                "candidate": candidate,
                "champion_before": st["champion"],
                "teacher": st["teacher"],
                "promoted": promoted,
                "score": result.score,
                "ci": [lo, hi],
                "games": result.games,
                "wins": result.wins,
                "losses": result.losses,
                "draws": result.draws,
                "value_logloss": report["value_logloss"],
                "value_accuracy": report["value_accuracy"],
                "policy_logloss": report["policy_logloss"],
                "policy_top1": report["policy_top1"],
                "baseline_logloss": report["baseline_logloss"],
                "t14_win": diag["t14_win"],
                "t15_win": diag["t15_win"],
                "data_used": [Path(p).name for p in train_data],
                "minutes": round((time.perf_counter() - t0) / 60.0, 1),
            }
        )
        _save_history(history)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="v7 统一双头 AlphaZero 连续迭代")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed-games", type=int, default=3000)
    parser.add_argument("--games", type=int, default=2400)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--hidden", type=int, nargs="+", default=[192, 96])
    parser.add_argument("--custom-ratio", type=float, default=0.25)
    parser.add_argument("--gate-margin", type=float, default=0.005, help="晋升需超过 50%% 的安全边际")
    parser.add_argument("--until", default=None, help="本地截止时间 YYYY-MM-DD HH:MM")
    args = parser.parse_args(argv)
    run(
        rounds=args.rounds,
        seed_games=args.seed_games,
        games=args.games,
        pairs=args.pairs,
        workers=args.workers,
        keep=args.keep,
        hidden=tuple(args.hidden),
        epochs=args.epochs,
        custom_ratio=args.custom_ratio,
        gate_margin=args.gate_margin,
        until=args.until,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
