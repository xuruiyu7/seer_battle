# -*- coding: utf-8 -*-
"""队伍文件：从 `data/teams/*.yaml` 读 6 只精灵（按序号引用 `data/pets`）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from seer.engine.pet import PetProfile, load_pet

TEAM_DIR = Path(__file__).resolve().parents[2] / "data" / "teams"
PET_DIR = Path(__file__).resolve().parents[2] / "data" / "pets"
TEAM_SIZE = 6


@dataclass
class Team:
    name: str
    members: List[PetProfile]

    def __len__(self) -> int:
        return len(self.members)


def _parse_ids(text: str) -> tuple:
    name = ""
    ids: List[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("name:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("- "):
            ids.append(line[2:].strip())
    return name, ids


def _find_pet(pet_id: str) -> Path:
    pet_id = str(pet_id)
    for path in sorted(PET_DIR.glob("*.yaml")):
        if path.stem.split("_")[0].lstrip("0") == pet_id.lstrip("0"):
            return path
    raise FileNotFoundError(f"没有找到序号 {pet_id} 的精灵")


def load_team(path: Path | str) -> Team:
    path = Path(path)
    name, ids = _parse_ids(path.read_text(encoding="utf-8"))
    if len(ids) != TEAM_SIZE:
        raise ValueError(f"{path.name} 需要 {TEAM_SIZE} 只，收到 {len(ids)}")
    members = [load_pet(_find_pet(pet_id)) for pet_id in ids]
    return Team(name=name or path.stem, members=members)


def load_teams(directory: Path | str = TEAM_DIR) -> Dict[str, Team]:
    directory = Path(directory)
    return {path.stem: load_team(path) for path in sorted(directory.glob("*.yaml"))}


__all__ = ["Team", "TEAM_SIZE", "load_team", "load_teams", "TEAM_DIR", "PET_DIR"]
