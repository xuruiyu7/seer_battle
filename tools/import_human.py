# -*- coding: utf-8 -*-
"""把 data/records/human 里的真人对局重建成训练样本。

    python tools/import_human.py --records data/records/human --out data/learn/human/r0.npz

每份记录里有种子、双方队伍和逐回合动作，可以原样重建：用同一个种子建队（AI 的
"meta:random" 也是同一种子抽的）、再按记录的动作逐步推进。重建后会核对最终胜负是否
和记录一致，不一致的直接跳过并报告。

样本 = 人类（p1）每个决策点的局面特征 + 整局胜负；没有搜索估值（v 记 NaN）。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seer.play.server import build_team  # noqa: E402
from seer.sim.battle import Battle  # noqa: E402


def replay(record: dict):
    """按记录重建对局，返回 battle；旧记录没有完整队伍配置时返回 None（无法忠实重建）。"""
    from seer.engine.pet import PetProfile

    if not (record.get("my_team_profiles") and record.get("ai_team_profiles")):
        return None
    seed = int(record["seed"])
    mine = [PetProfile(**d) for d in record["my_team_profiles"]]
    theirs = [PetProfile(**d) for d in record["ai_team_profiles"]]
    return Battle.pvp(mine, theirs, seed=seed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="导入真人对局")
    parser.add_argument("--records", default=str(ROOT / "data" / "records" / "human"))
    parser.add_argument("--out", default=str(ROOT / "data" / "learn" / "human" / "r0.npz"))
    parser.add_argument("--features", default="v2", choices=["v1", "v2"])
    args = parser.parse_args(argv)

    if args.features == "v2":
        from seer.learn.features2 import features
    else:
        from seer.learn.features import features

    files = sorted(Path(args.records).glob("*.json"))
    xs, ys, gids = [], [], []
    ok = bad = 0
    for index, path in enumerate(files):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("my_team") or "review" in path.stem:
            print(f"跳过 {path.name}（不是完整对局）")
            continue
        battle = replay(record)
        if battle is None:
            print(f"跳过 {path.name}：旧记录没存完整队伍配置，无法忠实重建")
            continue
        rows = []
        for turn in record.get("turns", []):
            if battle.finished:
                break
            if battle.decision_sides():
                rows.append(features(battle, "p1"))
            battle.apply(turn["actions"])
        winner = (battle.result or {}).get("winner")
        expected = (record.get("result") or {}).get("winner")
        if winner != expected:
            print(f"!! {path.name} 重建后胜负不一致（重建 {winner} / 记录 {expected}），跳过")
            bad += 1
            continue
        if not rows:
            print(f"跳过 {path.name}（没有采样点）")
            continue
        y = 0.5 if winner == "draw" else (1.0 if winner == "p1" else 0.0)
        xs.append(np.stack(rows))
        ys.append(np.full(len(rows), y, dtype=np.float32))
        gids.append(np.full(len(rows), index, dtype=np.int32))
        ok += 1
        print(f"OK {path.name}：{len(rows)} 个样本，{record.get('level')}，{'你赢' if y == 1.0 else ('你输' if y == 0.0 else '平局')}")

    if not xs:
        print("\n没有可用的对局")
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = np.concatenate(xs)
    np.savez_compressed(out, x=x, y=np.concatenate(ys), v=np.full(len(x), np.nan, dtype=np.float32),
                        game=np.concatenate(gids), source="human")
    print(f"\n导入 {ok} 局（跳过 {bad} 局），{len(x)} 个样本 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
