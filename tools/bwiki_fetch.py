#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 BWIKI API 拉取精灵 + 技能，生成可直接贴进 YAML 的技能行。

为什么需要它：BWIKI 的页面是 JS 渲染，直接抓 HTML 会被截断；MediaWiki API 返回原始
wikitext，完整且带命中率/先制/类别。批量查询接口一次可取多个技能页。

用法（需要网络；本机 CI 可跑）：
    python tools/bwiki_fetch.py --pet 306 --moves 惊涛骇浪,随风逐浪,水流喷射,克制
    python tools/bwiki_fetch.py --pet 306 --moves ... --cache tools/cache/306.json

`--cache` 会把 API 响应存到本地，之后可离线重跑：
    python tools/bwiki_fetch.py --pet 306 --moves ... --from-cache tools/cache/306.json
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

from wiki_parse import parse_pet, parse_skill  # noqa: E402

API = "https://wiki.biligame.com/seer/api.php"
UA = "seer-ai-plan/0.1 (data calibration)"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def api_parse(page: str) -> str:
    query = urllib.parse.urlencode(
        {"action": "parse", "page": page, "prop": "wikitext", "format": "json", "formatversion": "2"}
    )
    return fetch(f"{API}?{query}")


def api_pages(titles: Iterable[str]) -> Dict[str, str]:
    """批量取多个页面的 wikitext，返回 {title: content}。"""
    titles = list(titles)
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": "|".join(titles),
            "format": "json",
            "formatversion": "2",
        }
    )
    data = json.loads(fetch(f"{API}?{query}"))
    result: Dict[str, str] = {}
    for page in data.get("query", {}).get("pages", []):
        content = (
            page.get("revisions", [{}])[0]
            .get("slots", {})
            .get("main", {})
            .get("content")
        )
        if content:
            result[page["title"]] = content
    return result


def collect_pet(pet_id: int) -> dict:
    pet = parse_pet(api_parse(f"精灵:{pet_id}"))
    titles = [f"技能:{skill_id}" for skill_id, _ in pet["skills"]]
    skills = {}
    for title, content in api_pages(titles).items():
        try:
            skill = parse_skill(content)
        except ValueError:
            continue
        skills[skill["name"]] = skill
    pet["skill_data"] = skills
    return pet


def to_yaml_line(skill: dict) -> str:
    parts = [
        f"name: {skill['name']}",
        f"type: {skill['type']}",
        f"category: {skill['category']}",
        f"power: {skill['power']}",
        f"accuracy: {skill['accuracy']}",
        f"pp: {skill['pp']}",
        f"pp_max: {skill['pp']}",
    ]
    if skill["priority"]:
        parts.append(f"priority: {skill['priority']}")
    if skill["effect"]:
        parts.append(f'effect: "{skill["effect"]}"')
    return "  - {" + ", ".join(parts) + "}"


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(description="拉取 BWIKI 精灵/技能数据")
    parser.add_argument("--pet", type=int, required=True, help="精灵序号，如 306")
    parser.add_argument("--moves", required=True, help="逗号分隔的四个技能名")
    parser.add_argument("--cache", type=Path, help="把抓取结果写成 JSON")
    parser.add_argument("--from-cache", type=Path, help="离线读取缓存 JSON")
    args = parser.parse_args(argv)

    if args.from_cache:
        pet = json.loads(args.from_cache.read_text(encoding="utf-8"))
    else:
        pet = collect_pet(args.pet)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            args.cache.write_text(
                json.dumps(pet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    print(f"# {pet['name']}（{pet['id']}） 种族值：{pet['base_stats']} 合计 {pet['total']}")
    wanted = [name.strip() for name in args.moves.split(",") if name.strip()]
    missing = [name for name in wanted if name not in pet["skill_data"]]
    for name in wanted:
        if name in pet["skill_data"]:
            print(to_yaml_line(pet["skill_data"][name]))
    if missing:
        print(f"# 未在技能表找到：{', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
