#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 BWIKI 抓取每只精灵的全部可学技能（不只是四技能）。

流程：
  1) 精灵页（精灵:{id}）→ 技能字段里是 `技能ID-学习等级` 列表；
  2) 批量取技能页（技能:{id}）→ 属性/威力/命中/PP/先制/效果；
  3) 输出 data/build/bwiki_skills.json（含缓存与来源）。

用法：
    python tools/bwiki_all_skills.py [--limit N] [--cache tools/cache/bwiki_skills.json]
"""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from wiki_parse import parse_skill  # noqa: E402

API = "https://wiki.biligame.com/seer/api.php"
CTX = ssl._create_unverified_context()
UA = "seer-ai-plan/0.1 (skill database)"


def fetch(params: dict, retries: int = 3) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40, context=CTX) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise RuntimeError(f"fetch failed: {params} ({last})")


def pages_by_titles(titles: list, retries: int = 3) -> dict:
    """一次取多页 wikitext，返回 {title: text}。"""
    result = {}
    for start in range(0, len(titles), 40):
        batch = titles[start : start + 40]
        data = fetch(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": "2",
            }
        )
        pages = data.get("query", {}).get("pages", [])
        for page in pages:
            if page.get("missing"):
                continue
            revisions = page.get("revisions") or []
            if not revisions:
                continue
            content = (revisions[0].get("slots") or {}).get("main", {}).get("content", "")
            result[page["title"]] = content
        time.sleep(0.2)
    return result


def pet_ids() -> list:
    from seer.engine.pet import load_pet

    pets = []
    for path in sorted((ROOT / "data" / "pets").glob("*.yaml")):
        pet = load_pet(path)
        pets.append({"pet_key": path.stem, "id": str(pet.id), "name": pet.name})
    return pets


def parse_learn_list(wikitext: str) -> list:
    skills = []
    for line in wikitext.splitlines():
        if not line.strip().startswith("|技能="):
            continue
        value = line.split("=", 1)[1].strip()
        for chunk in value.split(";"):
            parts = chunk.strip().split("-")
            if len(parts) >= 2 and parts[0].isdigit():
                level = int(parts[1]) if parts[1].isdigit() else 0
                skills.append({"id": parts[0], "level": level})
    return skills


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache", default=str(ROOT / "tools" / "cache" / "bwiki_skills.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "build" / "bwiki_skills.json"))
    args = parser.parse_args()

    pets = pet_ids()
    if args.limit:
        pets = pets[: args.limit]
    pet_pages = pages_by_titles([f"精灵:{pet['id']}" for pet in pets])
    learned = {}
    skill_ids = set()
    for pet in pets:
        text = pet_pages.get(f"精灵:{pet['id']}", "")
        skills = parse_learn_list(text)
        learned[pet["pet_key"]] = {"id": pet["id"], "name": pet["name"], "skills": skills}
        skill_ids.update(item["id"] for item in skills)
    print(f"精灵 {len(pets)}，可学技能条目 {sum(len(v['skills']) for v in learned.values())}，去重技能 {len(skill_ids)}")

    skill_pages = pages_by_titles([f"技能:{sid}" for sid in sorted(skill_ids, key=int)])
    skills = {}
    failed = []
    for sid in skill_ids:
        text = skill_pages.get(f"技能:{sid}", "")
        if not text:
            failed.append(sid)
            continue
        try:
            skills[sid] = parse_skill(text)
            skills[sid]["id"] = int(sid)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{sid}:{exc}")
    print(f"技能详情 {len(skills)}/{len(skill_ids)}，失败 {len(failed)}")

    payload = {
        "source": API,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pets": learned,
        "skills": skills,
        "failed": failed,
    }
    cache = Path(args.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {out} / {cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
