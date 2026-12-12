#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把视频转录的 PVP 常见配置（data/meta/video_builds_raw.txt）变成引擎可用的精灵 YAML。

每行给出 序号/性格/特性/学习力/四技能名；种族值、属性、技能详情从 BWIKI 取：
- 技能名先精确匹配该精灵的可学技能，再按字形相似度 + 威力一致做模糊匹配（转录有错字）；
- 六项按 个体31 + 学习力 + 性格 由公式算出（视频面板值不全，且怀旧服无额外加成时一致）；
- 输出到 data/meta/pets/<序号>_<名字>[_n].yaml，与用户自己的 data/pets 分开。

    python tools/import_meta_builds.py            # 联网，结果缓存到 tools/cache/meta_bwiki.json
    python tools/import_meta_builds.py --offline  # 只用缓存
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "reference"))

from bwiki_fetch import api_pages, api_parse  # noqa: E402
from calibrate_stats import STAT_KEYS, nature_multiplier  # noqa: E402
from damage_model import calc_stat  # noqa: E402
from pet_yaml import dump_pet  # noqa: E402
from wiki_parse import parse_pet, parse_skill  # noqa: E402

RAW = ROOT / "data" / "meta" / "video_builds_raw.txt"
OUT = ROOT / "data" / "meta" / "pets"
CACHE = ROOT / "tools" / "cache" / "meta_bwiki.json"
EV_ORDER = ("atk", "def", "spa", "spd", "spe", "hp")
SOURCE = "B站《【赛尔号XIn计划】PVP精灵性格学习力整理》BV1Cy4c6LETV（2026-11-02）转录"


def parse_raw(path: Path = RAW) -> List[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pid, name, group, nature, ability, evs, moves = line.split("|")
        ev_values = [part.strip() for part in evs.split(",")]
        rows.append(
            {
                "id": pid.strip(),
                "name": name.strip(),
                "group": group.strip(),
                "nature": nature.strip(),
                "ability": ability.strip(),
                "evs": {key: (int(v) if v.isdigit() else None) for key, v in zip(EV_ORDER, ev_values)},
                "moves": [
                    (item.split(":")[0].strip(), None if item.split(":")[1].strip() in ("?", "") else int(item.split(":")[1]))
                    for item in moves.split(",")
                ],
            }
        )
    return rows


def _polite(call, *args, tries: int = 30):
    """BWIKI 会间歇性拒绝（HTTP 567，约一半请求）：请求间隔 2 秒，失败后等 4~8 秒重试，最多 30 次。"""
    import random as _random
    import time
    import urllib.error

    for attempt in range(tries):
        time.sleep(2.0)
        try:
            return call(*args)
        except urllib.error.HTTPError as error:
            if attempt == tries - 1:
                raise
            time.sleep(_random.uniform(4, 8))


_KNOWN = None


def _known_skills() -> Dict[int, dict]:
    """本地已有的技能详情（data/build/bwiki_skills.json + 之前取到的），按技能 ID。"""
    global _KNOWN
    if _KNOWN is None:
        _KNOWN = {}
        path = ROOT / "data" / "build" / "bwiki_skills.json"
        if path.exists():
            for sid, skill in json.loads(path.read_text(encoding="utf-8")).get("skills", {}).items():
                _KNOWN[int(sid)] = skill
        if CACHE.exists():
            for entry in json.loads(CACHE.read_text(encoding="utf-8")).values():
                for skill in entry.get("skill_data", {}).values():
                    if skill.get("id"):
                        _KNOWN[int(skill["id"])] = skill
    return _KNOWN


def fetch_species(pet_ids: List[str], cache: Dict[str, dict], offline: bool) -> Dict[str, dict]:
    for pid in pet_ids:
        key = str(int(pid))
        if key in cache or offline:
            continue
        pet = parse_pet(_polite(api_parse, f"精灵:{key}"))
        known = _known_skills()
        skills = {known[sid]["name"]: known[sid] for sid, _ in pet["skills"] if sid in known}
        titles = [f"技能:{skill_id}" for skill_id, _ in pet["skills"] if skill_id not in known]
        for start in range(0, len(titles), 25):
            for _, content in _polite(api_pages, titles[start : start + 25]).items():
                try:
                    skill = parse_skill(content)
                except ValueError:
                    continue
                skills[skill["name"]] = skill
                _known_skills()[int(skill["id"])] = skill
        pet["skill_data"] = skills
        cache[key] = pet
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  取到 {key} {pet['name']}：{len(skills)} 个技能", flush=True)
    return cache


def match_move(name: str, power: Optional[int], skills: Dict[str, dict]) -> Tuple[Optional[dict], float]:
    if name in skills:
        return skills[name], 1.0
    best, best_score = None, 0.0
    for skill in skills.values():
        ratio = difflib.SequenceMatcher(None, name, skill["name"]).ratio()
        if power is not None and int(skill.get("power") or 0) == power:
            ratio += 0.25
        if ratio > best_score:
            best, best_score = skill, ratio
    if best_score >= 0.6:
        return best, best_score
    # 兜底：同威力（属性技则同为 0）里字形最像的，相似度门槛降到 0.3
    same_power = [s for s in skills.values() if power is not None and int(s.get("power") or 0) == power]
    if same_power:
        pick = max(same_power, key=lambda s: difflib.SequenceMatcher(None, name, s["name"]).ratio())
        score = difflib.SequenceMatcher(None, name, pick["name"]).ratio()
        if score >= 0.3:
            return pick, score
    return None, best_score


def engine_move(skill: dict) -> dict:
    move = {
        "name": skill["name"],
        "type": skill["type"],
        "category": skill["category"],
        "power": int(skill["power"]),
        "accuracy": int(skill["accuracy"]),
        "pp": int(skill["pp"]),
        "pp_max": int(skill["pp"]),
    }
    if skill.get("priority"):
        move["priority"] = int(skill["priority"])
    if skill.get("effect"):
        move["effect"] = skill["effect"]
    return move


def split_types(raw_types: List[str]) -> List[str]:
    from sync_bwiki import split_types as split

    out: List[str] = []
    for item in raw_types:
        try:
            out.extend(split(item))
        except ValueError:
            out.append(item)
    return out


def _local_moves(pet_id: str) -> List[dict]:
    from validate_data import load_pet_file

    out: List[dict] = []
    for path in sorted((ROOT / "data" / "pets").glob("*.yaml")):
        if path.stem.split("_")[0].lstrip("0") == str(pet_id).lstrip("0"):
            out.extend(load_pet_file(path).get("moves") or [])
    return out


def build_profile(row: dict, species: dict) -> Tuple[dict, List[str]]:
    problems: List[str] = []
    evs = dict(row["evs"])
    if None in evs.values():
        known = sum(v for v in evs.values() if v is not None)
        missing = [k for k, v in evs.items() if v is None]
        for key in missing:
            evs[key] = max(0, (510 - known) // len(missing))
        problems.append(f"学习力看不清，按 510 补：{missing}")
    base = species["base_stats"]
    stats = {}
    for key in STAT_KEYS:
        mult = nature_multiplier(row["nature"], key) if key != "hp" else 1.0
        stats[key] = calc_stat(int(base[key]), 31, int(evs.get(key, 0)), level=100, nature=mult, is_hp=(key == "hp"))
    moves = []
    names = [n for n, _ in row["moves"]]
    for name, power in row["moves"]:
        taken_now = {m["name"] for m in moves} | {n for n in names if n != name}
        pool_now = {k: v for k, v in species["skill_data"].items() if k not in taken_now or k == name}
        skill, score = match_move(name, power, pool_now)
        if skill is None:
            # 先看用户自己 data/pets 里同物种的技能（同威力优先）
            local = _local_moves(row["id"])
            taken = {m["name"] for m in moves}
            options = [m for m in local if m["name"] not in taken]
            same = [m for m in options if power is not None and int(m.get("power") or 0) == power]
            if same:
                pick = max(same, key=lambda m: difflib.SequenceMatcher(None, name, m["name"]).ratio())
                moves.append(dict(pick))
                problems.append(f"技能 {name} 按 data/pets 同物种同威力取 {pick['name']}")
                continue
        if skill is None:
            # 不在该精灵的 BWIKI 技能表里（技能石/追加技能等）：在所有已知技能里按名字找
            pool = {s["name"]: s for s in _known_skills().values() if s.get("name")}
            skill, score = match_move(name, power, pool)
            if skill is not None:
                problems.append(f"技能 {name} 不在可学表里，按全局技能名匹配到 {skill['name']}")
        if skill is None:
            problems.append(f"技能没匹配上：{name}")
            continue
        if skill["name"] != name:
            problems.append(f"技能 {name} → {skill['name']}（相似度 {score:.2f}）")
        moves.append(engine_move(skill))
    pet = {
        "id": row["id"],
        "name": row["name"],
        "build": f"PVP常见-{row['nature']}",
        "types": split_types(species["types"]),
        "level": 100,
        "iv": 31,
        "nature": row["nature"],
        "ability": row["ability"] if row["ability"] != "-" else "未开启",
        "evs": {key: int(evs.get(key, 0)) for key in STAT_KEYS},
        "actual_stats": stats,
        "base_stats_derived": {key: int(base[key]) for key in STAT_KEYS},
        "source": SOURCE,
        "status": "视频转录 + BWIKI 种族值/技能；六项按公式计算",
        # 六项是公式算的、不含赛季 Buff 的能力值加成，打这个标记让引擎补上（custom_buffs.json 的 stat_mods）
        "flags": ["精灵Buff"],
        "moves": moves,
    }
    if int(row["id"]) == 261:
        pet["soul_seal"] = "攻击固伤30"
    return pet, problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    rows = parse_raw()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    try:
        fetch_species(sorted({r["id"] for r in rows}, key=int), cache, args.offline)
    finally:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.yaml"):
        old.unlink()
    counts: Dict[str, int] = {}
    report = []
    written = 0
    for row in rows:
        key = str(int(row["id"]))
        species = cache.get(key)
        if species is None:
            report.append(f"{row['id']} {row['name']}：BWIKI 没取到，跳过")
            continue
        pet, problems = build_profile(row, species)
        if len(pet["moves"]) != 4:
            report.append(f"{row['id']} {row['name']}：只匹配到 {len(pet['moves'])} 个技能，跳过（{problems}）")
            continue
        counts[key] = counts.get(key, 0) + 1
        suffix = "" if counts[key] == 1 else f"_{counts[key]}"
        path = OUT / f"{row['id']}_{row['name']}{suffix}.yaml"
        path.write_text(dump_pet(pet), encoding="utf-8")
        written += 1
        if problems:
            report.append(f"{row['id']} {row['name']}：" + "；".join(problems))
    print(f"写入 {written} 个配置到 {OUT}")
    for line in report:
        print("  " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
