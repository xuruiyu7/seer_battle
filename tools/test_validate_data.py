#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""validate_data.py 的单元测试。

运行：
    cd seer-ai-plan/tools
    python -m unittest test_validate_data -v
"""

from __future__ import annotations

import unittest

from validate_data import (
    Report,
    duplicate_pet_keys,
    load_pet_text,
    validate_buffs,
    validate_equipment,
    validate_pet,
)

PET_TEMPLATE = """id: {pid}
name: 测试精灵
build: "{pid}-个体31-坦率"
gender: 雄
types: ["水"]
level: 100
iv: 31
nature: 坦率
evs: {{hp: 252, atk: 0, def: 0, spa: 0, spd: 0, spe: 252}}
actual_stats: {{hp: 300, atk: 100, def: 100, spa: 100, spd: 100, spe: 100}}
moves:
  - {{name: 技能A, type: 水, power: 40, pp: 10, pp_max: 10}}
  - {{name: 技能B, type: "?", power: 0, pp: 5, pp_max: 5}}
  - {{name: 技能C, type: 普通, power: 60, pp: 20, pp_max: 20}}
  - {{name: 技能D, type: 水, power: 80, pp: 15, pp_max: 15}}
source: "test.png"
"""


def check(pet_text: str) -> Report:
    report = Report()
    validate_pet(load_pet_text(pet_text), report, "test.yaml")
    return report


BUFFS_OK = {
    "version": "test",
    "rules": [
        {
            "id": 1,
            "name": "测试buff",
            "text": "测试文本",
            "tags": ["move"],
            "move_overrides": [{"move": "技能A", "priority": 1}],
            "needs_design": False,
        }
    ],
}


class PetValidationTest(unittest.TestCase):
    def test_valid_pet_has_no_errors(self):
        self.assertEqual(check(PET_TEMPLATE.format(pid=1)).errors, [])

    def test_unknown_type_moves_are_counted_not_errors(self):
        report = check(PET_TEMPLATE.format(pid=1))
        self.assertEqual(report.errors, [])
        self.assertEqual(report.type_unknown_moves, 1)

    def test_ev_over_510_fails(self):
        text = PET_TEMPLATE.format(pid=1).replace(
            "evs: {hp: 252, atk: 0, def: 0, spa: 0, spd: 0, spe: 252}",
            "evs: {hp: 255, atk: 255, def: 0, spa: 0, spd: 0, spe: 255}",
        )
        self.assertTrue(any("510" in e for e in check(text).errors))

    def test_three_moves_fails(self):
        text = PET_TEMPLATE.format(pid=1).replace(
            "  - {name: 技能D, type: 水, power: 80, pp: 15, pp_max: 15}\n", ""
        )
        self.assertTrue(any("正好 4 个" in e for e in check(text).errors))

    def test_unknown_nature_fails(self):
        text = PET_TEMPLATE.format(pid=1).replace("nature: 坦率", "nature: 不存在的性格")
        self.assertTrue(any("未知性格" in e for e in check(text).errors))

    def test_duplicate_id_and_build_detected(self):
        text = PET_TEMPLATE.format(pid=1)
        dups = duplicate_pet_keys([("a.yaml", load_pet_text(text)), ("b.yaml", load_pet_text(text))])
        self.assertEqual(len(dups), 1)

    def test_same_id_different_build_is_allowed(self):
        a = load_pet_text(PET_TEMPLATE.format(pid=1))
        b = load_pet_text(
            PET_TEMPLATE.format(pid=1).replace('build: "1-个体31-坦率"', 'build: "1-个体28-固执"')
        )
        self.assertEqual(duplicate_pet_keys([("a.yaml", a), ("b.yaml", b)]), [])


class BuffValidationTest(unittest.TestCase):
    def test_valid_buffs_pass(self):
        report = Report()
        validate_buffs(BUFFS_OK, report, "custom_buffs.json", {1})
        self.assertEqual(report.errors, [])

    def test_duplicate_buff_id_fails(self):
        data = {"version": "test", "rules": [BUFFS_OK["rules"][0], dict(BUFFS_OK["rules"][0])]}
        report = Report()
        validate_buffs(data, report, "custom_buffs.json", {1})
        self.assertTrue(any("重复" in e for e in report.errors))

    def test_empty_text_fails(self):
        rule = dict(BUFFS_OK["rules"][0], text="")
        data = {"version": "test", "rules": [rule]}
        report = Report()
        validate_buffs(data, report, "custom_buffs.json", {1})
        self.assertTrue(any("text" in e for e in report.errors))


class TestEquipment(unittest.TestCase):
    def test_validate_equipment(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "ok.yaml").write_text(
                "id: x\nname: 测试\nslot: emblem\nstats:\n  spe: 10\n", encoding="utf-8"
            )
            Path(tmp, "bad.yaml").write_text(
                "id: y\nname: 测试\nslot: ring\nstats:\n  spe: 1\n", encoding="utf-8"
            )
            report = Report()
            count = validate_equipment(Path(tmp), report)
            self.assertEqual(count, 2)
            self.assertEqual(len(report.errors), 1)


if __name__ == "__main__":
    unittest.main()
