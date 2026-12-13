# -*- coding: utf-8 -*-
"""对手配置先验库：每个物种的若干候选配置（性格/学习力/技能）及其先验权重。

怀旧服没有赛前预览，对手的 6 只、每只的性格/学习力/技能都看不到，只能边打边推断。
这里先用一个**合成先验**（真实环境的使用率未知，见 docs/mechanics_checklist.md A12）：

- 物种：`data/pets` 里的每个物种等权；
- 数值：存档配置（0.5）、极速型（0.25：速度 + 主攻满，性格 +速 -副攻）、
  耐久型（0.25：体力 + 主攻满，性格 +主攻 -副攻）；
- 技能：存档四技能（0.65）、把最弱的攻击技能换成可学池里最强的本系主攻技能（0.35）。

以后有真实使用率时，只需替换权重或在 `extra` 里补候选。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from seer.engine import paths  # noqa: F401
from seer.engine.damage import stab_multiplier
from seer.engine.effects import parse_effect
from seer.engine.pet import PetProfile, load_pet
from calibrate_stats import NATURES

ROOT = Path(__file__).resolve().parents[2]
PET_DIR = ROOT / "data" / "pets"
META_DIR = ROOT / "data" / "meta" / "pets"
SKILL_FILE = ROOT / "data" / "build" / "bwiki_skills.json"
META_SKILL_CACHE = ROOT / "tools" / "cache" / "meta_bwiki.json"

STAT_PRIORS = {"base": 0.5, "speed": 0.25, "bulk": 0.25}
MOVE_PRIORS = {"base": 0.65, "alt": 0.35}
#: 视频里的 PVP 常见配置更可信：存档（=视频配置）权重更高（用户 2026-11-29：天梯上多数就是视频那种配置）
META_STAT_PRIORS = {"base": 0.8, "speed": 0.1, "bulk": 0.1}
#: 合并库里用户自己的存档（data/pets）不是对手的典型配置，权重打折
OWN_BUILD_WEIGHT = 0.3
META_MOVE_PRIORS = {"base": 0.75, "alt": 0.25}


@dataclass(frozen=True)
class Candidate:
    key: str  # 物种内唯一，如 "306_a/speed/alt"
    species: str
    profile: PetProfile
    prior: float


def _nature_for(up: str, down: str) -> Optional[str]:
    for name, pair in NATURES.items():
        if tuple(pair) == (up, down):
            return name
    return None


def main_attack_stat(profile: PetProfile) -> str:
    physical = sum(int(m.get("power") or 0) for m in profile.moves if m.get("category") == "physical")
    special = sum(int(m.get("power") or 0) for m in profile.moves if m.get("category") == "special")
    return "atk" if physical >= special else "spa"


def stat_variants(profile: PetProfile) -> Dict[str, PetProfile]:
    """存档 / 极速 / 耐久三种数值配置（缺种族值的精灵只保留存档）。"""
    variants = {"base": profile}
    if len(profile.base_stats) < 6:
        return variants
    main = main_attack_stat(profile)
    off = "spa" if main == "atk" else "atk"
    plans = {
        "speed": (_nature_for("spe", off), {"hp": 6, main: 252, "spe": 252}),
        "bulk": (_nature_for(main, off), {"hp": 252, main: 252, "spe": 6}),
    }
    seen = {tuple(sorted(profile.computed_stats().items()))}
    for label, (nature, evs) in plans.items():
        if nature is None:
            continue
        full = {key: 0 for key in ("hp", "atk", "def", "spa", "spd", "spe")}
        full.update(evs)
        variant = replace(profile, nature=nature, evs=full, build=f"{profile.build}|{label}")
        stats = tuple(sorted(variant.computed_stats().items()))
        if stats in seen:
            continue
        seen.add(stats)
        variants[label] = variant
    return variants


def _load_skill_pool() -> Dict[str, List[dict]]:
    if not SKILL_FILE.exists():
        return {}
    data = json.loads(SKILL_FILE.read_text(encoding="utf-8"))
    skills = data.get("skills", {})
    pool: Dict[str, List[dict]] = {}
    for entry in data.get("pets", {}).values():
        moves = []
        for item in entry.get("skills", []):
            skill = skills.get(str(item.get("id")))
            if skill:
                moves.append(skill)
        pool[str(entry.get("id"))] = moves
    if META_SKILL_CACHE.exists():
        meta = json.loads(META_SKILL_CACHE.read_text(encoding="utf-8"))
        for pid, entry in meta.items():
            moves = list(entry.get("skill_data", {}).values())
            for key in {pid, pid.zfill(3)}:
                pool.setdefault(key, moves)
    return pool


def _engine_move(skill: dict) -> dict:
    pp = int(skill.get("pp") or 5)
    move = {
        "name": skill["name"],
        "type": skill.get("type"),
        "category": skill.get("category"),
        "power": int(skill.get("power") or 0),
        "accuracy": int(skill.get("accuracy") or 100),
        "pp": pp,
        "pp_max": pp,
    }
    if skill.get("priority"):
        move["priority"] = int(skill["priority"])
    if skill.get("effect"):
        move["effect"] = skill["effect"]
    return move


def alt_moveset(profile: PetProfile, pool: Sequence[dict]) -> Optional[List[dict]]:
    """把最弱的攻击技能换成可学池里最强的本系主攻技能；找不到合适的返回 None。"""
    main = main_attack_stat(profile)
    category = "physical" if main == "atk" else "special"
    attacks = [i for i, m in enumerate(profile.moves) if int(m.get("power") or 0) > 0]
    if len(attacks) < 2:
        return None
    weakest = min(attacks, key=lambda i: int(profile.moves[i].get("power") or 0))
    held = {m["name"] for m in profile.moves}
    options = [
        s
        for s in pool
        if s.get("category") == category
        and stab_multiplier(s.get("type"), profile.types) > 1.0
        and int(s.get("power") or 0) > int(profile.moves[weakest].get("power") or 0)
        and int(s.get("accuracy") or 0) >= 95
        and s.get("name") not in held
        and not parse_effect(str(s.get("effect") or "")).get("unknown")
    ]
    if not options:
        return None
    best = max(options, key=lambda s: (int(s.get("power") or 0), int(s.get("accuracy") or 0)))
    moves = [dict(m) for m in profile.moves]
    moves[weakest] = _engine_move(best)
    return moves


class BuildLibrary:
    def __init__(self, candidates: Dict[str, List[Candidate]], species_weight: Optional[Dict[str, float]] = None):
        self._candidates = candidates
        self.species_weight = species_weight or {species: 1.0 for species in candidates}

    def species(self) -> List[str]:
        return list(self._candidates)

    def candidates(self, species: str) -> List[Candidate]:
        return self._candidates.get(str(species), [])

    def prior(self, species: str) -> Dict[str, float]:
        cands = self.candidates(species)
        total = sum(c.prior for c in cands) or 1.0
        return {c.key: c.prior / total for c in cands}

    def get(self, species: str, key: str) -> Candidate:
        for cand in self.candidates(species):
            if cand.key == key:
                return cand
        raise KeyError(f"{species}/{key}")

    def most_likely(self, species: str) -> Candidate:
        return max(self.candidates(species), key=lambda c: c.prior)

    def sample_build(self, species: str, rng: random.Random) -> Candidate:
        cands = self.candidates(species)
        return rng.choices(cands, weights=[c.prior for c in cands])[0]

    def sample_species(self, rng: random.Random, count: int, exclude: Iterable[str] = ()) -> List[str]:
        pool = [s for s in self._candidates if s not in set(exclude)]
        chosen: List[str] = []
        for _ in range(min(count, len(pool))):
            weights = [self.species_weight.get(s, 1.0) for s in pool]
            pick = rng.choices(pool, weights=weights)[0]
            chosen.append(pick)
            pool.remove(pick)
        return chosen

    def sample_team(self, rng: random.Random, size: int = 6) -> List[PetProfile]:
        return [self.sample_build(s, rng).profile for s in self.sample_species(rng, size)]

    @classmethod
    def default(
        cls,
        pet_dir: Path = PET_DIR,
        *,
        stat_priors: Dict[str, float] = STAT_PRIORS,
        move_priors: Dict[str, float] = MOVE_PRIORS,
        prefix: str = "",
    ) -> "BuildLibrary":
        STAT_PRIORS, MOVE_PRIORS = stat_priors, move_priors  # noqa: N806
        pool = _load_skill_pool()
        candidates: Dict[str, List[Candidate]] = {}
        for path in sorted(Path(pet_dir).glob("*.yaml")):
            base = load_pet(path)
            species = str(base.id).lstrip("0") or "0"
            alt = alt_moveset(base, pool.get(str(base.id), []))
            movesets = {"base": base.moves}
            if alt is not None:
                movesets["alt"] = alt
            stat_total = sum(STAT_PRIORS[label] for label in stat_variants(base))
            move_total = sum(MOVE_PRIORS[label] for label in movesets)
            for s_label, s_profile in stat_variants(base).items():
                for m_label, moves in movesets.items():
                    profile = s_profile if m_label == "base" else replace(s_profile, moves=[dict(m) for m in moves])
                    prior = STAT_PRIORS[s_label] / stat_total * MOVE_PRIORS[m_label] / move_total
                    candidates.setdefault(species, []).append(
                        Candidate(f"{prefix}{path.stem}/{s_label}/{m_label}", species, profile, prior)
                    )
        # 同物种多个存档（如 306_a / 306_b）：权重在存档之间平分
        for species, cands in candidates.items():
            files = {c.key.split("/")[0] for c in cands}
            if len(files) > 1:
                candidates[species] = [replace(c, prior=c.prior / len(files)) for c in cands]
        return cls(candidates)


def species_key(profile: PetProfile) -> str:
    return str(profile.id).lstrip("0") or "0"


def base_stem(key: str) -> str:
    """候选键 → 它所属的存档（"meta:125_萨格罗斯/speed/alt" → "meta:125_萨格罗斯"）。"""
    return key.split("/", 1)[0]


_DEFAULT: Optional[BuildLibrary] = None
_META: Optional[BuildLibrary] = None


def default_library() -> BuildLibrary:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = BuildLibrary.default()
    return _DEFAULT


_MERGED: Optional[BuildLibrary] = None


def merged_library() -> BuildLibrary:
    """data/pets（用户自己的）+ 常见配置库，同物种的候选合在一起（自定义阵容 / 对弈用）。"""
    global _MERGED
    if _MERGED is None:
        candidates: Dict[str, List[Candidate]] = {}
        for library, weight in ((meta_library(), 1.0), (default_library(), OWN_BUILD_WEIGHT)):
            for species in library.species():
                cands = library.candidates(species)
                total = sum(c.prior for c in cands) or 1.0
                # 每个库内先归一，再按库的可信度加权：常见配置为主，用户自己的存档为辅
                candidates.setdefault(species, []).extend(replace(c, prior=c.prior / total * weight) for c in cands)
        _MERGED = BuildLibrary(candidates)
    return _MERGED


def meta_library() -> BuildLibrary:
    """PVP 常见配置库（视频转录，data/meta/pets）。"""
    global _META
    if _META is None:
        _META = BuildLibrary.default(
            META_DIR, stat_priors=META_STAT_PRIORS, move_priors=META_MOVE_PRIORS, prefix="meta:"
        )
    return _META


__all__ = ["BuildLibrary", "Candidate", "default_library", "meta_library", "merged_library", "base_stem", "species_key", "stat_variants", "alt_moveset"]
