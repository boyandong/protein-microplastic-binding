import sqlite3
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DatabaseSchemaTests(unittest.TestCase):
    def test_schema_creates_all_core_tables(self):
        sql = (ROOT / "schema" / "interaction_database.sql").read_text(encoding="utf-8")
        database = sqlite3.connect(":memory:")
        database.executescript(sql)
        tables = {
            row[0]
            for row in database.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        self.assertTrue({"protein", "plastic", "experiment", "observation", "evidence", "sequence_region"} <= tables)


if __name__ == "__main__":
    unittest.main()

