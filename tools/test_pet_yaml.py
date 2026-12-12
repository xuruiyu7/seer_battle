#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pet_yaml.dump_pet 的往返测试。

运行（在 seer-ai-plan/tools 下）：
    python -m unittest test_pet_yaml -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pet_yaml import dump_pet
from validate_data import load_pet_file, load_pet_text

PETS = Path(__file__).resolve().parent.parent / "data" / "pets"


class TestPetYaml(unittest.TestCase):
    def test_roundtrip_preserves_fields(self):
        for name in ("359_布林克克", "306_鲁斯王_a", "798_卡修斯"):
            original = load_pet_file(PETS / f"{name}.yaml")
            text = dump_pet(original)
            again = load_pet_text(text)
            for key in ("id", "name", "types", "level", "iv", "nature", "evs", "actual_stats"):
                self.assertEqual(again[key], original[key], (name, key))
            self.assertEqual(len(again["moves"]), 4, name)
            self.assertEqual(
                [m["name"] for m in again["moves"]],
                [m["name"] for m in original["moves"]],
                name,
            )

    def test_quotes_effect_with_comma(self):
        pet = {
            "id": "1",
            "name": "测试",
            "types": ["水"],
            "level": 100,
            "iv": 31,
            "nature": "固执",
            "evs": {"hp": 0},
            "actual_stats": {"hp": 1},
            "moves": [
                {"name": "技能", "type": "水", "category": "special", "power": 1,
                 "accuracy": 100, "pp": 1, "pp_max": 1, "effect": "a, b"},
            ],
        }
        text = dump_pet(pet)
        self.assertIn('"a, b"', text)
        self.assertEqual(load_pet_text(text)["moves"][0]["effect"], "a, b")


if __name__ == "__main__":
    unittest.main()
