# -*- coding: utf-8 -*-
"""精灵档案：把 data/pets/*.yaml 变成引擎可直接用的对象。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from seer.engine import paths  # noqa: F401  （确保 reference/、tools/ 在 sys.path）
from calibrate_stats import NATURES, STAT_KEYS, nature_multiplier
from validate_data import load_pet_file

STAT_CN = {
    "hp": "体力",
    "atk": "攻击",
    "def": "防御",
    "spa": "特攻",
    "spd": "特防",
    "spe": "速度",
}


@dataclass(frozen=True)
class PetProfile:
    """一只精灵的完整配置（物种 + 个体 + 性格 + 学习力 + 四技能）。"""

    id: str
    name: str
    types: tuple
    level: int
    iv: int
    nature: str
    ability: str
    evs: Dict[str, int]
    actual_stats: Dict[str, int]
    base_stats: Dict[str, int]
    moves: List[dict] = field(default_factory=list)
    gender: Optional[str] = None
    build: str = ""
    source: str = ""
    stat_bonus: Dict[str, int] = field(default_factory=dict)
    flags: tuple = ()
    soul_seal: str = ""

    def computed_stats(self, *, allow_partial: bool = False) -> Dict[str, int]:
        """由种族值/个体/学习力/性格重算六项。

        `allow_partial=True` 时只算有种族值的项（用于 070/601/609 这类待补图鉴的精灵）；
        默认要求六项齐全，缺项抛 ValueError。
        """
        from damage_model import calc_stat

        missing = [key for key in STAT_KEYS if key not in self.base_stats]
        # 缺种族值但面板有实测值时，直接用面板值补齐（如 070 雷伊特训形态）
        fillable = {key for key in missing if key in self.actual_stats}
        if missing and not allow_partial and not fillable:
            raise ValueError(f"{self.name} 缺少种族值：{missing}")
        result: Dict[str, int] = {}
        for key in STAT_KEYS:
            if key not in self.base_stats:
                continue
            mult = nature_multiplier(self.nature, key) if key != "hp" else 1.0
            value = calc_stat(
                int(self.base_stats[key]),
                self.iv,
                int(self.evs.get(key, 0)),
                level=self.level,
                nature=mult,
                is_hp=(key == "hp"),
            )
            # 面板红色数值：刻印/称号/套装等额外加成，直接加在最终值上
            result[key] = value + int(self.stat_bonus.get(key, 0))
        for key in STAT_KEYS:
            if key in result:
                continue
            if key in self.actual_stats:
                result[key] = int(self.actual_stats[key])
            elif not allow_partial:
                raise ValueError(f"{self.name} 缺少种族值：{key}")
        return result

    def stat_mismatches(self) -> Dict[str, tuple]:
        """返回 {项: (实测, 重算)}，只包含对不上的项；缺种族值的项跳过。"""
        computed = self.computed_stats(allow_partial=True)
        return {
            key: (self.actual_stats[key], value)
            for key, value in computed.items()
            if self.actual_stats.get(key) != value
        }


def load_pet(path: Path | str) -> PetProfile:
    path = Path(path)
    data = load_pet_file(path)
    moves = data.get("moves") or []
    if len(moves) != 4:
        raise ValueError(f"{path.name}: 技能必须 4 个，收到 {len(moves)}")
    return PetProfile(
        id=str(data["id"]),
        name=str(data["name"]),
        types=tuple(data.get("types") or ()),
        level=int(data.get("level", 100)),
        iv=int(data["iv"]),
        nature=str(data["nature"]),
        ability=str(data.get("ability", "未开启")),
        evs=dict(data["evs"]),
        actual_stats=dict(data["actual_stats"]),
        base_stats=dict(data.get("base_stats_derived") or {}),
        moves=list(moves),
        gender=data.get("gender"),
        build=str(data.get("build", "")),
        source=str(data.get("source", "")),
        stat_bonus=dict(data.get("stat_bonus") or {}),
        flags=tuple(data.get("flags") or ()),
        soul_seal=str(data.get("soul_seal") or ""),
    )


def load_pets(directory: Path | str) -> Dict[str, PetProfile]:
    """按 "<id>_<name>" 的键加载整个目录（同 id 多只会带后缀，用文件名区分）。"""
    directory = Path(directory)
    pets: Dict[str, PetProfile] = {}
    for path in sorted(directory.glob("*.yaml")):
        pets[path.stem] = load_pet(path)
    return pets
