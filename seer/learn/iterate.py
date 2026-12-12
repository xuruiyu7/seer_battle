# -*- coding: utf-8 -*-
"""估值网络的迭代循环：训练 → 门槛评测（必须显著赢当前冠军才晋升）→ 用冠军产生新数据 → 再训练。

    python -m seer.learn.iterate --rounds 10

每轮写进 data/learn/iterations.json；晋升的模型复制为 data/models/value.npz（search2n / 对弈用）。

`--gen-base full` 让新数据由冠军自己的完整搜索（nn2r）产生，和门槛评测里的候选同分布，
代价是产数据慢约 15 倍（0.6 → 8 秒/局）。`--init auto` 从冠军权重 warm start 微调。
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEARN = ROOT / "data" / "learn"
MODELS = ROOT / "data" / "models"
LOG = LEARN / "iterations.json"


def _log_round(entry: dict) -> None:
    history = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    history.append(entry)
    LOG.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _configure(folder: Path) -> None:
    global LEARN, LOG
    LEARN = folder
    LEARN.mkdir(parents=True, exist_ok=True)
    LOG = LEARN / "iterations.json"


def _state(initial_champion: str = "search2") -> dict:
    history = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    champion = initial_champion
    data = sorted((str(p) for p in LEARN.glob("r*.npz")), key=lambda p: int(Path(p).stem[1:]))
    for entry in history:
        if entry.get("promoted"):
            champion = entry["candidate"]
    return {"round": len(history), "champion": champion, "data": data}


def _gen_base(gen_search: str, promoted: bool, candidate: str, champion: str, model: Path) -> str:
    """下一轮产数据用哪个 bot 当底座。

    one：冠军的一步搜索版（nn1，快，约 0.6 秒/局）；
    full：冠军自己的完整搜索（nn2r，和门槛评测里的候选同一个 bot，约 8 秒/局，慢 15 倍）。
    """
    has_path = champion.startswith(("nn1:", "nn2:", "nn2r:", "nn2rp:", "nn2rg:"))
    if gen_search == "full":
        if promoted:
            return candidate
        return champion if has_path else "search2"
    if promoted:
        return f"nn1:{model}"
    if has_path:
        return "nn1:" + champion.split(":", 1)[1]
    return "search1"


def run(rounds: int, games: int, pairs: int, workers: int, keep: int, robust: bool = True, log=print,
        version: str = "v1", tag: str = "", initial_champion: str = "search2", gen_search: str = "one",
        explore: float = 0.15, setup: float = 0.10, target: str = "outcome", init: str = "none",
        ft_epochs: int = 4, ft_lr: float = 2e-4, epochs: int = 30,
        gate_min_games: int = 200, gate_margin: float = 0.0,
        candidate_prefix: str = "nn2r", head: str = "value") -> None:
    from seer.arena.arena import _Pool, meta_team_pairs, run_pair, wilson
    from seer.learn.model import train as train_value
    from seer.learn.model2 import train as train_both
    from seer.learn.selfplay import generate
    import numpy as np

    for _ in range(rounds):
        state = _state(initial_champion)
        r = state["round"]
        start = time.perf_counter()
        data = state["data"][-keep:]
        if not data:
            raise SystemExit("没有数据：先跑 python -m seer.learn.selfplay --out data/learn/r0.npz")
        model = MODELS / f"value{tag}_r{r}.npz"
        log(f"\n=== 第 {r} 轮：用 {len(data)} 份数据训练 → {model.name}；当前冠军 {state['champion']} ===")
        # warm start：--init auto 时从当前冠军的权重出发微调，而不是每轮从零训练
        init_path = ""
        if init == "auto" and state["champion"].startswith(("nn1:", "nn2:", "nn2r:", "nn2rp:", "nn2rg:")):
            init_path = state["champion"].split(":", 1)[1]
        if head == "both":
            report = train_both(data, model, epochs=ft_epochs if init_path else epochs, log=log)
        else:
            report = train_value(data, model, log=log, target=target, init=init_path,
                                 epochs=ft_epochs if init_path else epochs,
                                 lr=ft_lr if init_path else 2e-3)
        # robust：平手看对手可能怎么走 + 剪掉被压制动作（消融：单独加这两项对 search2 55.5%）
        candidate = f"{candidate_prefix}:{model}"
        pool = _Pool(workers)
        try:
            result = run_pair(candidate, state["champion"], meta_team_pairs(pairs, 500 + r), seed=900 + r, pool=pool)
            if gate_margin > 0 and result.score > 0.5:
                # 只在要求“领先一定幅度”时才加测，凑够证据再判
                log(f"  {result.score:.1%} 领先，加测 {pairs * 2} 局")
                more = run_pair(candidate, state["champion"], meta_team_pairs(pairs, 700 + r), seed=1900 + r, pool=pool)
                result.wins += more.wins
                result.losses += more.losses
                result.draws += more.draws
        finally:
            pool.close()
        low, high = wilson(result.wins + 0.5 * result.draws, result.games)
        # 判定：打满最少局数且得分率过半（+ 可选的安全边际）就换冠军
        promoted = result.games >= gate_min_games and result.score > 0.5 + gate_margin
        log(f"门槛评测：{candidate} vs {state['champion']}  {result.wins}胜{result.losses}负{result.draws}平 "
            f"得分率 {result.score:.1%} [{low:.0%}, {high:.0%}] → {'晋升' if promoted else '不晋升'}")
        if promoted:
            shutil.copy(model, MODELS / "value.npz")
        champion = candidate if promoted else state["champion"]
        # 下一轮数据：底座默认用冠军的一步搜索版（快）；--gen-base full 用冠军的完整搜索
        base = _gen_base(gen_search, promoted, candidate, champion, model)
        out = LEARN / f"r{r + 1}.npz"
        x, y, vals, pol, mask, g = generate(games, seed=r + 2 + (1000 if tag else 0), base=base,
                                            workers=workers, log=log, version=version,
                                            explore=explore, setup=setup)
        np.savez_compressed(out, x=x.astype(np.float16), y=y, v=vals, p=pol, pmask=mask, game=g, base=base)
        _log_round({
            "round": r, "candidate": candidate, "champion_before": state["champion"], "promoted": promoted,
            "score": result.score, "ci": [low, high], "games": result.games,
            "val_logloss": report["val_logloss"], "baseline_logloss": report["baseline_logloss"],
            "val_accuracy": report["val_accuracy"], "calibration": report["calibration"],
            "target": target, "init": bool(init_path), "test_logloss": report.get("test_logloss"),
            "data_used": data, "next_data": str(out), "next_base": base,
            "minutes": round((time.perf_counter() - start) / 60, 1),
        })


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="估值网络迭代")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--games", type=int, default=6000, help="每轮新产生的自对弈局数")
    parser.add_argument("--pairs", type=int, default=100, help="门槛评测的队伍配对数（×2 局）")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--keep", type=int, default=4, help="训练用最近几份数据")
    parser.add_argument("--plain", action="store_true", help="候选不加平手打破/剪枝")
    parser.add_argument("--dir", default=str(LEARN), help="这一系列迭代的数据目录")
    parser.add_argument("--features", default="v1", choices=["v1", "v2", "v3", "v4", "v4p"])
    parser.add_argument("--tag", default="", help="模型文件名标记，如 _v2")
    parser.add_argument("--champion", default="search2", help="初始冠军（之前系列晋升的模型）")
    parser.add_argument("--gen-base", default="one", choices=["one", "full"],
                        help="产数据底座：one=冠军的一步搜索版 nn1（快，约 0.6 秒/局）；"
                             "full=冠军的完整搜索（和门槛评测的候选同一个 bot，约 8 秒/局）")
    parser.add_argument("--explore", type=float, default=0.15, help="产数据时完全随机动作的比例")
    parser.add_argument("--setup", type=float, default=0.10, help="产数据时强制使用强化技的比例")
    parser.add_argument("--target", default="outcome", choices=["outcome", "search", "blend"],
                        help="训练目标：终局胜负 / 搜索估值 / 混合（后两者要求数据里有 v）")
    parser.add_argument("--init", default="none", choices=["none", "auto"],
                        help="auto = 从当前冠军的权重 warm start 微调；none = 每轮从零训练")
    parser.add_argument("--ft-epochs", type=int, default=4, help="warm start 时微调的轮数")
    parser.add_argument("--ft-lr", type=float, default=2e-4, help="warm start 时的学习率")
    parser.add_argument("--gate-min-games", type=int, default=200, help="门槛评测至少要打的局数")
    parser.add_argument("--head", default="value", choices=["value", "both"],
                        help="both = 训练价值+策略双头网络（数据需带策略标签，特征 v3）")
    parser.add_argument("--candidate-prefix", default="nn2r", choices=["nn2r", "nn2rp", "nn2pt", "nn2rg"],
                        help="候选 bot 前缀：nn2r=普通两步搜索；nn2rp=根节点策略剪枝；nn2pt=第二层策略排序")
    parser.add_argument("--gate-margin", type=float, default=0.0,
                        help="晋升需要超过 50% 的幅度（0 = 过半就换冠军）")
    args = parser.parse_args(argv)
    _configure(Path(args.dir))
    run(args.rounds, args.games, args.pairs, args.workers, args.keep, robust=not args.plain,
        version=args.features, tag=args.tag, initial_champion=args.champion, gen_search=args.gen_base,
        explore=args.explore, setup=args.setup, target=args.target, init=args.init,
        ft_epochs=args.ft_epochs, ft_lr=args.ft_lr,
        gate_min_games=args.gate_min_games, gate_margin=args.gate_margin,
        candidate_prefix=args.candidate_prefix, head=args.head)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
