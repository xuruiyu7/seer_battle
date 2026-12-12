# -*- coding: utf-8 -*-
"""补做 / 复核某一轮的门槛评测：把候选和冠军打足局数，按同一套 Wilson 规则判定是否晋升。

    python -m seer.learn.gate --dir data/learn/v2 \
        --candidate data/models/value_v2_r10.npz \
        --champion "nn2r:data/models/value_v2_r0.npz" \
        --pairs 300 --write

--write：晋升时把候选复制成 data/models/value.npz，并把这一轮的记录补进 <dir>/iterations.json
（沿用 iterate.py 的记录格式，`_state` 会据此接着往下编号）。

队伍和种子跟 iterate.py 一致：第 r 轮用 meta_team_pairs(pairs, 500 + r)、seed=900 + r。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from seer.learn.iterate import MODELS, _configure, _log_round

ROOT = Path(__file__).resolve().parents[2]


def _round_of(path: Path) -> int:
    m = re.search(r"_r(\d+)\.npz$", path.name)
    if not m:
        raise SystemExit(f"从文件名看不出轮次：{path.name}（应形如 value_v2_r10.npz）")
    return int(m.group(1))


def _meta(path: Path) -> dict:
    data = np.load(path)
    out = {}
    for key in ("val_logloss", "baseline_logloss", "val_accuracy", "data"):
        name = f"meta_{key}"
        if name in data:
            out[key] = str(data[name])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="补做门槛评测")
    parser.add_argument("--dir", default=str(ROOT / "data" / "learn" / "v2"))
    parser.add_argument("--candidate", required=True, help="候选模型文件，如 data/models/value_v2_r10.npz")
    parser.add_argument("--champion", required=True, help="冠军 bot，如 nn2r:<模型路径>")
    parser.add_argument("--pairs", type=int, default=300, help="队伍配对数（局数 = 2×pairs）")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--write", action="store_true", help="写回 iterations.json；晋升时更新 value.npz")
    parser.add_argument("--seed", type=int, default=0, help="默认 900 + 轮次（与 iterate 一致）")
    parser.add_argument("--team-seed", type=int, default=0, help="抽队伍的种子，默认 500 + 轮次；换一批队伍就改这个")
    parser.add_argument("--prefix", default="nn2r", choices=["nn2r", "nn2pt", "nn3pt", "duct", "duct600", "nn2rp", "nn2rg"],
                        help="候选 bot 前缀（默认 nn2r）")
    args = parser.parse_args(argv)

    from seer.arena.arena import _Pool, meta_team_pairs, run_pair, wilson

    _configure(Path(args.dir))
    candidate_path = Path(args.candidate).resolve()
    r = _round_of(candidate_path)
    seed = args.seed or 900 + r
    candidate = f"{args.prefix}:{candidate_path}"

    print(f"第 {r} 轮复核：{candidate_path.name} vs {args.champion}", flush=True)
    print(f"{args.pairs} 对 = {args.pairs * 2} 局，种子 {seed}", flush=True)
    start = time.perf_counter()
    pool = _Pool(args.workers)
    try:
        result = run_pair(candidate, args.champion, meta_team_pairs(args.pairs, args.team_seed or (500 + r)), seed=seed, pool=pool)
    finally:
        pool.close()
    low, high = wilson(result.wins + 0.5 * result.draws, result.games)
    # 判定跟 iterate.py 一致：局数够、得分率过半就晋升
    promoted = result.games >= 200 and result.score > 0.5
    print(f"结果：{result.wins}胜{result.losses}负{result.draws}平  得分率 {result.score:.1%} "
          f"[{low:.0%}, {high:.0%}] → {'晋升' if promoted else '不晋升'}", flush=True)
    print(f"PROMOTED={1 if promoted else 0}  SCORE={result.score:.4f}  GAMES={result.games}", flush=True)

    if args.write:
        meta = _meta(candidate_path)
        if promoted:
            shutil.copy(candidate_path, MODELS / "value.npz")
            print(f"已把 {candidate_path.name} 复制为 data/models/value.npz", flush=True)
        _log_round({
            "round": r, "candidate": candidate, "champion_before": args.champion, "promoted": promoted,
            "score": result.score, "ci": [low, high], "games": result.games,
            "val_logloss": float(meta.get("val_logloss", "nan")),
            "baseline_logloss": float(meta.get("baseline_logloss", "nan")),
            "val_accuracy": float(meta.get("val_accuracy", "nan")),
            "calibration": [], "data_used": meta.get("data", ""), "next_data": "", "next_base": "",
            "minutes": round((time.perf_counter() - start) / 60, 1),
            "note": f"补做门槛评测：{args.pairs} 对",
        })
        history = json.loads((Path(args.dir) / "iterations.json").read_text(encoding="utf-8"))
        print(f"已写入 iterations.json（共 {len(history)} 轮）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
