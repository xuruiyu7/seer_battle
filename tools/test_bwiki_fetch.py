#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bwiki_fetch.py 的离线测试（用真实 API 抓取的 306 缓存）。

运行（在 seer-ai-plan/tools 下）：
    python -m unittest test_bwiki_fetch -v
"""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from bwiki_fetch import main, to_yaml_line

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pet_306.json"


class TestBwikiFetch(unittest.TestCase):
    def test_to_yaml_line_with_priority_and_effect(self):
        skill = json.loads(FIXTURE.read_text(encoding="utf-8"))["skill_data"]["水流喷射"]
        line = to_yaml_line(skill)
        self.assertIn("category: special", line)
        self.assertIn("priority: 1", line)
        self.assertTrue(line.startswith("  - {"))

    def test_status_skill_line(self):
        skill = json.loads(FIXTURE.read_text(encoding="utf-8"))["skill_data"]["随风逐浪"]
        line = to_yaml_line(skill)
        self.assertIn("category: status", line)
        self.assertIn("accuracy: 100", line)

    def test_offline_cache_prints_four_lines(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                [
                    "--pet", "306",
                    "--moves", "惊涛骇浪,随风逐浪,水流喷射,克制",
                    "--from-cache", str(FIXTURE),
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().count("  - {"), 4)
        self.assertIn("鲁斯王", out.getvalue())

    def test_missing_move_returns_error(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(
                [
                    "--pet", "306",
                    "--moves", "不存在的技能",
                    "--from-cache", str(FIXTURE),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("未在技能表找到", err.getvalue())


if __name__ == "__main__":
    unittest.main()
