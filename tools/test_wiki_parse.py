#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wiki_parse.py 的测试（样本取自 BWIKI API 的实际响应）。

运行（在 seer-ai-plan/tools 下）：
    python -m unittest test_wiki_parse -v
"""

from __future__ import annotations

import json
import unittest

from wiki_parse import extract_wikitext, parse_kv, parse_pet, parse_skill

PET_359 = """{{精灵
|ID=359
|名称=布林克克
|种类=136
|属性=水
|体力=110
|攻击=118
|防御=94
|特攻=98
|特防=82
|速度=90
|总和=592
|性别=雌
|技能=10006-1;20004-6;10878-11;10883-16;20142-20;10321-25;10323-30;20395-35;10879-38;10324-41;20141-44;10881-47;20125-50;10884-54;20396-58;10880-62;10885-66;20397-70;10882-74;20143-78
}}"""

SKILL_10882 = """{{技能
|技能序号=10882
|技能名称=混沌潮汐
|技能类型=物理攻击
|技能属性=水
|威力=150
|次数=10
|先制=0
|命中率=100%
|暴击概率=1/16
|效果ID=4
|技能效果=技能使用成功时，20%改变自身特攻等级+1
}}"""


class TestWikiParse(unittest.TestCase):
    def test_extract_wikitext_from_api_json(self):
        payload = json.dumps({"parse": {"title": "技能:10882", "wikitext": SKILL_10882}})
        self.assertEqual(extract_wikitext(payload), SKILL_10882)

    def test_parse_pet_stats_and_skills(self):
        pet = parse_pet(PET_359)
        self.assertEqual(pet["id"], 359)
        self.assertEqual(pet["name"], "布林克克")
        self.assertEqual(pet["types"], ["水"])
        self.assertEqual(pet["base_stats"]["hp"], 110)
        self.assertEqual(pet["base_stats"]["spe"], 90)
        self.assertEqual(pet["total"], 592)
        self.assertEqual(pet["skills"][0], (10006, 1))
        self.assertEqual(pet["skills"][-1], (20143, 78))

    def test_parse_skill(self):
        skill = parse_skill(SKILL_10882)
        self.assertEqual(skill["name"], "混沌潮汐")
        self.assertEqual(skill["category"], "physical")
        self.assertEqual(skill["type"], "水")
        self.assertEqual(skill["power"], 150)
        self.assertEqual(skill["accuracy"], 100)
        self.assertEqual(skill["priority"], 0)
        self.assertIn("特攻等级+1", skill["effect"])

    def test_parse_kv_ignores_braces(self):
        fields = parse_kv("{{x\n|a=1\n|b=2\n}}")
        self.assertEqual(fields, {"a": "1", "b": "2"})

    def test_unknown_category_raises(self):
        bad = SKILL_10882.replace("物理攻击", "魔法攻击")
        with self.assertRaises(ValueError):
            parse_skill(bad)


if __name__ == "__main__":
    unittest.main()
