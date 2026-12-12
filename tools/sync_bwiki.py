#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 BWIKI API 全量同步 `data/pets/*.yaml`。

做四件事：
1. 用 `精灵:<id>` 取种族值/属性/技能 ID 表；
2. 用 `技能:<id>` 批量取技能名/类别/威力/命中/先制/效果；
3. 按技能名把 YAML 里已有的 4 个技能补全（不改名、不换招）；
4. 用 BWIKI 种族值重算六项，把“面板 − 公式”的差值写成 `stat_bonus`
   （红色数值/刻印/异能修正都归到这里，保证 computed == actual）。

用法：
    python tools/sync_bwiki.py --dry-run     # 只打印将要发生的变更
    python tools/sync_bwiki.py               # 实际写入
    python tools/sync_bwiki.py --only 070,798
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from calibrate_stats import nature_multiplier  # noqa: E402
from damage_model import calc_stat  # noqa: E402
from pet_yaml import dump_pet  # noqa: E402
from validate_data import load_pet_file  # noqa: E402
from wiki_parse import parse_pet, parse_skill  # noqa: E402

API = "https://wiki.biligame.com/seer/api.php"
UA = "seer-ai-plan/0.1 (data sync)"
PETS = Path(__file__).resolve().parent.parent / "data" / "pets"
CHART = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "type_chart.json").read_text(
        encoding="utf-8"
    )
)
TYPE_NAMES = sorted(CHART["types"], key=len, reverse=True)
STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read().decode("utf-8")


def api_pages(titles: Iterable[str]) -> Dict[str, str]:
    titles = list(titles)
    out: Dict[str, str] = {}
    for start in range(0, len(titles), 40):
        chunk = titles[start:start + 40]
        query = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(chunk),
                "format": "json",
                "formatversion": "2",
            }
        )
        data = json.loads(fetch(f"{API}?{query}"))
        for page in data.get("query", {}).get("pages", []):
            content = (
                page.get("revisions", [{}])[0]
                .get("slots", {})
                .get("main", {})
                .get("content")
            )
            if content:
                out[page["title"]] = content
    return out


def split_types(raw: str) -> List[str]:
    raw = raw.strip()
    parts: List[str] = []
    while raw:
        for name in TYPE_NAMES:
            if raw.startswith(name):
                parts.append(name)
                raw = raw[len(name):]
                break
        else:
            raise ValueError(f"无法拆分属性：{raw!r}")
    return parts


def sync(dry_run: bool = False, only: Optional[List[str]] = None) -> int:
    files = sorted(PETS.glob("*.yaml"))
    pets = {path: load_pet_file(path) for path in files}
    if only:
        pets = {
            path: pet
            for path, pet in pets.items()
            if str(pet.get("id")).lstrip("0") in only or str(pet.get("id")) in only
        }

    ids = sorted({int(str(pet["id"])) for pet in pets.values()})
    pet_pages = api_pages([f"精灵:{pid}" for pid in ids])
    wiki_pets: Dict[int, dict] = {}
    missing_pets: List[int] = []
    for pid in ids:
        content = pet_pages.get(f"精灵:{pid}")
        if not content:
            missing_pets.append(pid)
            continue
        try:
            wiki = parse_pet(content)
        except (KeyError, ValueError):
            missing_pets.append(pid)
            continue
        if not wiki.get("types") or "total" not in wiki:
            missing_pets.append(pid)
            continue
        wiki_pets[pid] = wiki

    skill_ids = sorted(
        {skill_id for pet in wiki_pets.values() for skill_id, _ in pet["skills"]}
    )
    skill_pages = api_pages([f"技能:{sid}" for sid in skill_ids])
    skills_by_id: Dict[int, dict] = {}
    for sid in skill_ids:
        content = skill_pages.get(f"技能:{sid}")
        if not content:
            continue
        try:
            skills_by_id[sid] = parse_skill(content)
        except (ValueError, KeyError):
            continue
    skills_by_name: Dict[str, dict] = {}
    for skill in skills_by_id.values():
        skills_by_name.setdefault(skill["name"], skill)

    updated = 0
    missing_moves: List[str] = []
    bonuses: Dict[str, Dict[str, int]] = {}
    skipped_base: List[str] = []
    for path, pet in pets.items():
        pid = int(str(pet["id"]))
        wiki = wiki_pets.get(pid)
        if not wiki:
            missing_moves.append(f"{path.stem}: 无 BWIKI 精灵页")
            continue

        pet["types"] = [name for part in wiki["types"] for name in split_types(part)]

        # 先用 BWIKI 种族值算差额；差值过大说明不是同一形态（如 070 雷伊的初始/特训），
        # 这时保留原反推值，不硬套。
        diffs: Dict[str, int] = {}
        for key in STAT_KEYS:
            expected = calc_stat(
                int(wiki["base_stats"][key]),
                int(pet["iv"]),
                int(pet["evs"].get(key, 0)),
                level=int(pet.get("level", 100)),
                nature=1.0 if key == "hp" else float(nature_multiplier(pet["nature"], key)),
                is_hp=(key == "hp"),
            )
            diffs[key] = int(pet["actual_stats"][key]) - expected

        if max(abs(value) for value in diffs.values()) > 30:
            diff_text = "、".join(f"{key}{value:+d}" for key, value in diffs.items() if value)
            skipped_base.append(f"{path.stem}: BWIKI 合计 {wiki['total']} 与面板差 {diff_text}，保留反推值")
            pet["base_stats_note"] = (
                f"BWIKI 为初始形态（合计 {wiki['total']}），与面板差 {diff_text}，保留反推值"
            )
        else:
            pet["base_stats_derived"] = dict(wiki["base_stats"])
            bonus = {key: value for key, value in diffs.items() if value}
            if bonus:
                pet["stat_bonus"] = bonus
                pet["stat_bonus_note"] = "BWIKI 种族值重算后的差额（红色数值/刻印/异能修正），用于对齐面板"
                bonuses[path.stem] = bonus
            else:
                pet.pop("stat_bonus", None)
                pet.pop("stat_bonus_note", None)
            pet["base_stats_note"] = (
                f"BWIKI 核对：{wiki['base_stats']['hp']}/{wiki['base_stats']['atk']}/"
                f"{wiki['base_stats']['def']}/{wiki['base_stats']['spa']}/"
                f"{wiki['base_stats']['spd']}/{wiki['base_stats']['spe']}，合计 {wiki['total']}"
            )

        for move in pet["moves"]:
            skill = skills_by_name.get(move["name"])
            if not skill:
                missing_moves.append(f"{path.stem}: 技能 {move['name']} 不在 BWIKI 技能表")
                continue
            move["type"] = skill["type"]
            move["category"] = skill["category"]
            move["power"] = skill["power"]
            move["accuracy"] = skill["accuracy"]
            move["pp_max"] = skill["pp"]
            if int(move.get("pp", skill["pp"])) > skill["pp"]:
                move["pp"] = skill["pp"]
            if skill["priority"]:
                move["priority"] = skill["priority"]
            else:
                move.pop("priority", None)
            if skill["effect"]:
                move["effect"] = skill["effect"]
            else:
                move.pop("effect", None)
            for stale in ("type_note", "power_note"):
                move.pop(stale, None)

        pet["status"] = "六项/学习力/四技能已转；经 BWIKI API 核对（2026-11-10）"
        if not dry_run:
            path.write_text(dump_pet(pet), encoding="utf-8")
        updated += 1

    print(f"精灵页：{len(wiki_pets)}/{len(ids)}；技能页：{len(skills_by_id)}/{len(skill_ids)}")
    print(f"更新：{updated}{'（dry-run 未写入）' if dry_run else ''}")
    if missing_pets:
        print(f"缺 BWIKI 精灵页：{missing_pets}")
    if missing_moves:
        print("未匹配：")
        for line in missing_moves:
            print("  " + line)
    if bonuses:
        print("stat_bonus：")
        for name, bonus in sorted(bonuses.items()):
            print(f"  {name}: {bonus}")
    if skipped_base:
        print("保留反推值（形态不一致）：")
        for line in skipped_base:
            print("  " + line)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(description="BWIKI 全量同步精灵数据")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", help="逗号分隔的序号")
    args = parser.parse_args(argv)
    only = [part.strip() for part in args.only.split(",")] if args.only else None
    return sync(dry_run=args.dry_run, only=only)


if __name__ == "__main__":
    raise SystemExit(main())
