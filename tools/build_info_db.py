#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成赛尔号信息库（SQLite + JSON 快照）。

数据来源：
  - data/pets/*.yaml                  当前配置（面板/四技能/特性）
  - data/custom_buffs.json            主场/专属 Buff
  - data/type_chart.json              属性克制
  - data/build/bwiki_skills.json      BWIKI 全量可学技能（tools/bwiki_all_skills.py）

表：
  pets            精灵档案
  moves           技能库（BWIKI 官方技能序号 + 我们配置里的补充）
  pet_skills      精灵全部可学技能（含学习等级、是否当前携带）
  pet_moves       当前四技能槽位
  abilities       特性字典
  buffs           赛季主场 Buff / 专属 Buff
  type_chart      属性克制表
  meta            版本与来源
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seer.engine.abilities import SPECIAL_ABILITIES, TYPE_ABILITIES, ability_passives  # noqa: E402
from seer.engine.effects import parse_effect  # noqa: E402
from seer.engine.pet import load_pet  # noqa: E402

ABILITY_TEXT = {
    "流水": "水属性技能伤害 +5%",
    "飞空": "飞行属性技能伤害 +5%",
    "炎火": "火属性技能伤害 +5%",
    "魔幻": "超能属性技能伤害 +5%",
    "叶绿": "草属性技能伤害 +5%",
    "碎裂": "地面属性技能伤害 +5%",
    "战意": "战斗属性技能伤害 +5%",
    "冰霜": "冰属性技能伤害 +5%",
    "平衡": "普通属性技能伤害 +5%",
    "坚硬": "受到伤害 -5%",
    "精准": "命中率 +5%",
    "回避": "被击中率 -5%",
    "会心": "暴击率 +5%",
    "瞬杀": "3% 秒杀",
    "反击": "受击 5% 对方攻击 -1",
    "回神": "体力 ≤1/8 时 3% 回满血",
    "顽强": "致死时 3% 留 1 血",
    "慌张": "受普通攻击 3% 使对方害怕",
    "坚韧": "受击 5% 自身特防 +1",
    "借风": "受击 5% 自身速度 +1",
    "未开启": "无效果",
}


def synthetic_id(name: str) -> str:
    return "MV" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8].upper()


def spec_json(effect: str) -> str:
    return json.dumps(
        parse_effect(effect),
        ensure_ascii=False,
        default=lambda o: f"{o.numerator}/{o.denominator}" if isinstance(o, Fraction) else str(o),
    )


def load_roster() -> set:
    path = ROOT / "data" / "build" / "1v1_mix10_v21.json"
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["name"] for row in data.get("ranking", [])}


def move_row(move_id: str, name: str, **kwargs) -> dict:
    return {
        "move_id": move_id,
        "name": name,
        "type": kwargs.get("type") or "",
        "category": kwargs.get("category") or "",
        "power": int(kwargs.get("power") or 0),
        "accuracy": int(kwargs.get("accuracy") or 100),
        "pp": int(kwargs.get("pp") or 0),
        "pp_max": int(kwargs.get("pp_max") or kwargs.get("pp") or 0),
        "priority": int(kwargs.get("priority") or 0),
        "crit_rate": str(kwargs.get("crit_rate") or "1/16"),
        "effect": kwargs.get("effect") or "",
        "effect_spec": spec_json(str(kwargs.get("effect") or "")),
        "source": kwargs.get("source") or "yaml",
        "official_id": kwargs.get("official_id"),
    }


def build(db_path: Path, json_path: Path) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    roster = load_roster()
    buffs_data = json.loads((ROOT / "data" / "custom_buffs.json").read_text(encoding="utf-8"))
    type_data = json.loads((ROOT / "data" / "type_chart.json").read_text(encoding="utf-8"))
    bwiki_path = ROOT / "data" / "build" / "bwiki_skills.json"
    bwiki = json.loads(bwiki_path.read_text(encoding="utf-8")) if bwiki_path.exists() else {"pets": {}, "skills": {}}
    bwiki_pets = bwiki.get("pets", {})
    bwiki_skills = bwiki.get("skills", {})

    moves: dict = {}
    for sid, skill in bwiki_skills.items():
        move_id = f"S{sid}"
        moves[move_id] = move_row(
            move_id,
            skill.get("name", ""),
            type=skill.get("type"),
            category=skill.get("category"),
            power=skill.get("power"),
            accuracy=skill.get("accuracy"),
            pp=skill.get("pp"),
            priority=skill.get("priority"),
            crit_rate=skill.get("crit_rate"),
            effect=skill.get("effect"),
            source="bwiki",
            official_id=int(sid),
        )

    pets = []
    pet_moves = []
    pet_skills = []
    for path in sorted((ROOT / "data" / "pets").glob("*.yaml")):
        pet = load_pet(path)
        pet_key = path.stem
        stats = pet.computed_stats()
        row = {
            "pet_key": pet_key,
            "pet_id": pet.id,
            "name": pet.name,
            "types": ",".join(pet.types),
            "level": pet.level,
            "nature": pet.nature,
            "iv": pet.iv,
            "ability": pet.ability,
            "gender": pet.gender or "",
            "flags": ",".join(pet.flags),
            "build": pet.build,
            "source": pet.source,
            "in_roster": int(pet_key in roster),
            **{f"stat_{k}": v for k, v in stats.items()},
            **{f"base_{k}": v for k, v in pet.base_stats.items()},
            **{f"ev_{k}": v for k, v in pet.evs.items()},
        }
        for key in ("hp", "atk", "def", "spa", "spd", "spe"):
            row.setdefault(f"stat_{key}", 0)
            row.setdefault(f"base_{key}", 0)
            row.setdefault(f"ev_{key}", 0)
        pets.append(row)

        name_to_id = {}
        for item in bwiki_pets.get(pet_key, {}).get("skills", []):
            sid = item["id"]
            move_id = f"S{sid}"
            name = moves.get(move_id, {}).get("name", "")
            if name:
                name_to_id.setdefault(name, move_id)
            pet_skills.append({"pet_key": pet_key, "move_id": move_id, "level": int(item.get("level", 0)), "equipped": 0})

        equipped_ids = []
        for slot, move in enumerate(pet.moves, 1):
            move_id = name_to_id.get(move["name"])
            if move_id is None:
                move_id = synthetic_id(move["name"])
                if move_id not in moves:
                    moves[move_id] = move_row(
                        move_id,
                        move["name"],
                        type=move.get("type"),
                        category=move.get("category"),
                        power=move.get("power"),
                        accuracy=move.get("accuracy"),
                        pp=move.get("pp"),
                        pp_max=move.get("pp_max"),
                        priority=move.get("priority"),
                        effect=move.get("effect"),
                        source="yaml",
                    )
            equipped_ids.append(move_id)
            pet_moves.append({"pet_key": pet_key, "slot": slot, "move_id": move_id})
        for item in pet_skills:
            if item["pet_key"] == pet_key and item["move_id"] in equipped_ids:
                item["equipped"] = 1

    buffs = []
    for rule in buffs_data.get("rules", []):
        buffs.append(
            {
                "buff_id": rule.get("id"),
                "name": rule.get("name", ""),
                "text": rule.get("text", ""),
                "tags": ",".join(rule.get("tags") or []),
                "needs_design": int(bool(rule.get("needs_design"))),
                "stat_mods": json.dumps(rule.get("stat_mods") or {}, ensure_ascii=False),
                "passives": json.dumps(rule.get("passive") or [], ensure_ascii=False),
                "move_overrides": json.dumps(rule.get("move_overrides") or [], ensure_ascii=False),
            }
        )

    abilities = []
    names = set(ABILITY_TEXT) | set(TYPE_ABILITIES) | set(SPECIAL_ABILITIES)
    for name in sorted(names):
        abilities.append(
            {
                "name": name,
                "description": ABILITY_TEXT.get(name, ""),
                "passives": json.dumps(list(ability_passives(name)), ensure_ascii=False),
            }
        )

    chart = []
    for attack, row in type_data.get("single", {}).items():
        for defend, mult in row.items():
            chart.append({"attack": attack, "defend": defend, "multiplier": float(mult)})

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE pets(
            pet_key TEXT PRIMARY KEY, pet_id TEXT, name TEXT, types TEXT, level INTEGER,
            nature TEXT, iv INTEGER, ability TEXT, gender TEXT, flags TEXT, build TEXT,
            source TEXT, in_roster INTEGER,
            stat_hp INTEGER, stat_atk INTEGER, stat_def INTEGER, stat_spa INTEGER, stat_spd INTEGER, stat_spe INTEGER,
            base_hp INTEGER, base_atk INTEGER, base_def INTEGER, base_spa INTEGER, base_spd INTEGER, base_spe INTEGER,
            ev_hp INTEGER, ev_atk INTEGER, ev_def INTEGER, ev_spa INTEGER, ev_spd INTEGER, ev_spe INTEGER
        );
        CREATE TABLE moves(
            move_id TEXT PRIMARY KEY, name TEXT, type TEXT, category TEXT,
            power INTEGER, accuracy INTEGER, pp INTEGER, pp_max INTEGER, priority INTEGER,
            crit_rate TEXT, effect TEXT, effect_spec TEXT, source TEXT, official_id INTEGER
        );
        CREATE TABLE pet_skills(
            pet_key TEXT, move_id TEXT, level INTEGER, equipped INTEGER,
            PRIMARY KEY(pet_key, move_id),
            FOREIGN KEY(pet_key) REFERENCES pets(pet_key),
            FOREIGN KEY(move_id) REFERENCES moves(move_id)
        );
        CREATE TABLE pet_moves(
            pet_key TEXT, slot INTEGER, move_id TEXT,
            PRIMARY KEY(pet_key, slot),
            FOREIGN KEY(pet_key) REFERENCES pets(pet_key),
            FOREIGN KEY(move_id) REFERENCES moves(move_id)
        );
        CREATE TABLE abilities(name TEXT PRIMARY KEY, description TEXT, passives TEXT);
        CREATE TABLE buffs(
            buff_id INTEGER PRIMARY KEY, name TEXT, text TEXT, tags TEXT, needs_design INTEGER,
            stat_mods TEXT, passives TEXT, move_overrides TEXT
        );
        CREATE TABLE type_chart(attack TEXT, defend TEXT, multiplier REAL, PRIMARY KEY(attack, defend));
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        """
    )
    conn.executemany(
        "INSERT INTO pets VALUES(:pet_key,:pet_id,:name,:types,:level,:nature,:iv,:ability,:gender,:flags,:build,"
        ":source,:in_roster,:stat_hp,:stat_atk,:stat_def,:stat_spa,:stat_spd,:stat_spe,"
        ":base_hp,:base_atk,:base_def,:base_spa,:base_spd,:base_spe,"
        ":ev_hp,:ev_atk,:ev_def,:ev_spa,:ev_spd,:ev_spe)",
        pets,
    )
    conn.executemany(
        "INSERT INTO moves VALUES(:move_id,:name,:type,:category,:power,:accuracy,:pp,:pp_max,:priority,"
        ":crit_rate,:effect,:effect_spec,:source,:official_id)",
        list(moves.values()),
    )
    conn.executemany("INSERT OR REPLACE INTO pet_skills VALUES(:pet_key,:move_id,:level,:equipped)", pet_skills)
    conn.executemany("INSERT INTO pet_moves VALUES(:pet_key,:slot,:move_id)", pet_moves)
    conn.executemany("INSERT INTO abilities VALUES(:name,:description,:passives)", abilities)
    conn.executemany("INSERT INTO buffs VALUES(:buff_id,:name,:text,:tags,:needs_design,:stat_mods,:passives,:move_overrides)", buffs)
    conn.executemany("INSERT INTO type_chart VALUES(:attack,:defend,:multiplier)", chart)
    meta = {
        "version": "seer-info-2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pets": str(len(pets)),
        "moves": str(len(moves)),
        "pet_skills": str(len(pet_skills)),
        "bwiki_skills": str(len(bwiki_skills)),
        "buffs": str(len(buffs)),
        "note": "moves 同时含 BWIKI 官方技能（move_id=S官方序号）与配置补充；魂印暂缺",
    }
    conn.executemany("INSERT INTO meta VALUES(?,?)", list(meta.items()))
    conn.commit()
    conn.close()

    snapshot = {
        "meta": meta,
        "pets": pets,
        "moves": list(moves.values()),
        "pet_skills": pet_skills,
        "pet_moves": pet_moves,
        "abilities": abilities,
        "buffs": buffs,
        "type_chart": chart,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1), encoding="utf-8")
    skill_md = ROOT / "data" / "build" / "all_skills_by_pet.md"
    write_skill_markdown(skill_md, snapshot)
    print(f"写入 {db_path}（pets={len(pets)} moves={len(moves)} pet_skills={len(pet_skills)} buffs={len(buffs)}）")
    print(f"写入 {skill_md}")
    print(f"写入 {json_path}")
    return 0



def write_skill_markdown(path: Path, snapshot: dict) -> None:
    """每只精灵一节，列出 BWIKI 全部可学技能。"""
    moves = {row["move_id"]: row for row in snapshot["moves"]}
    by_pet: dict = {}
    for item in snapshot["pet_skills"]:
        by_pet.setdefault(item["pet_key"], []).append(item)
    lines = [
        "# 每只精灵的全部可学技能（BWIKI）",
        "",
        "> 来源：BWIKI 精灵页「技能」字段 + 技能页详情；✔ 表示当前配置携带。",
        "> 学习等级 0 表示初始/未标注。",
        "",
    ]
    for pet in sorted(snapshot["pets"], key=lambda row: (not row["in_roster"], row["pet_key"])):
        skills = sorted(by_pet.get(pet["pet_key"], []), key=lambda item: (item["level"], item["move_id"]))
        if not skills:
            continue
        lines.append(f"## {pet['name']}（{pet['pet_key']}）")
        lines.append("")
        lines.append("| 等级 | 技能 | 属性 | 威力 | 命中 | 效果 | 携带 |")
        lines.append("|---|---|---|---|---|---|---|")
        for item in skills:
            move = moves[item["move_id"]]
            mark = "✔" if item["equipped"] else ""
            effect = (move.get("effect") or "").replace("|", "／")
            lines.append(
                f"| {item['level']} | {move['name']} | {move['type']} | {move['power']} | "
                f"{move['accuracy']} | {effect} | {mark} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(ROOT / "data" / "seer_info.db"))
    parser.add_argument("--json", default=str(ROOT / "data" / "build" / "seer_info.json"))
    args = parser.parse_args()
    return build(Path(args.db), Path(args.json))


if __name__ == "__main__":
    raise SystemExit(main())
