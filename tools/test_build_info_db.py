# -*- coding: utf-8 -*-
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from build_info_db import build


class TestBuildInfoDb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.db = root / "seer.db"
        cls.json = root / "seer.json"
        build(cls.db, cls.json)
        cls.conn = sqlite3.connect(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.tmp.cleanup()

    def test_counts(self):
        self.assertEqual(self.conn.execute("select count(*) from pets").fetchone()[0], 49)
        self.assertEqual(self.conn.execute("select count(*) from pet_moves").fetchone()[0], 196)
        self.assertEqual(
            self.conn.execute("select count(*) from pet_skills where equipped=1").fetchone()[0], 188
        )
        self.assertEqual(self.conn.execute("select count(*) from moves").fetchone()[0], 715)
        self.assertEqual(self.conn.execute("select count(*) from pet_skills").fetchone()[0], 821)
        self.assertEqual(
            self.conn.execute("select count(*) from moves where source='bwiki'").fetchone()[0], 707
        )
        self.assertEqual(self.conn.execute("select count(*) from buffs").fetchone()[0], 32)
        self.assertEqual(
            self.conn.execute("select count(*) from pets where in_roster=1").fetchone()[0], 48
        )

    def test_every_pet_has_four_moves(self):
        rows = self.conn.execute(
            "select pet_key,count(*) from pet_moves group by pet_key having count(*)<>4"
        ).fetchall()
        self.assertEqual(rows, [])

    def test_move_rows_valid(self):
        rows = self.conn.execute("select name,type,category,power,accuracy from moves").fetchall()
        self.assertTrue(all(row[1] for row in rows))
        self.assertTrue(all(0 <= row[3] <= 300 for row in rows))
        self.assertTrue(all(0 < row[4] <= 100 for row in rows))

    def test_effect_spec_is_json(self):
        for (spec,) in self.conn.execute("select effect_spec from moves"):
            json.loads(spec)

    def test_json_snapshot(self):
        data = json.loads(self.json.read_text(encoding="utf-8"))
        self.assertEqual(len(data["pets"]), 49)
        self.assertEqual(len(data["pet_moves"]), 196)


if __name__ == "__main__":
    unittest.main()
