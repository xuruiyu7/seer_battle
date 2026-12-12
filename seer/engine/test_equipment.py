#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""装备数据结构测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from seer.engine.equipment import Equipment, apply_equipment, load_equipment, load_equipments

SAMPLE = """id: 601_speed
name: 速度刻印
slot: emblem
stats:
  spe: 10
"""


class TestEquipment(unittest.TestCase):
    def _write(self, directory: str, name: str, text: str) -> Path:
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_and_apply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "speed.yaml", SAMPLE)
            item = load_equipment(path)
            self.assertEqual(item.id, "601_speed")
            self.assertEqual(item.stats, {"spe": 10})
            stats = apply_equipment({"spe": 241, "hp": 400}, [item])
            self.assertEqual(stats["spe"], 251)
            self.assertEqual(stats["hp"], 400)

    def test_load_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(tmp, "a.yaml", SAMPLE)
            self._write(tmp, "b.yaml", SAMPLE.replace("601_speed", "602").replace("速度刻印", "体力刻印").replace("spe: 10", "hp: 20"))
            items = load_equipments(tmp)
            self.assertEqual(len(items), 2)

    def test_invalid_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "bad.yaml", SAMPLE.replace("slot: emblem", "slot: ring"))
            with self.assertRaises(ValueError):
                load_equipment(path)

    def test_unknown_stat(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "bad2.yaml", SAMPLE.replace("spe: 10", "luck: 1"))
            with self.assertRaises(ValueError):
                load_equipment(path)


    def test_combatant_merges_equipment(self):
        from seer.engine.combatant import Combatant
        from seer.engine.pet import load_pet

        profile = load_pet(Path(__file__).resolve().parents[2] / "data" / "pets" / "306_鲁斯王_a.yaml")
        base = Combatant.from_pet(profile)
        boosted = Combatant.from_pet(
            profile, equipment=[Equipment("x", "测试刻印", "emblem", {"hp": 20, "spe": 10})]
        )
        self.assertEqual(boosted.max_hp, base.max_hp + 20)
        self.assertEqual(boosted.stats["spe"], base.stats["spe"] + 10)


if __name__ == "__main__":
    unittest.main()
