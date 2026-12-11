import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from config.settings import DATABASE_PATH

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS students (
 student_id TEXT PRIMARY KEY, student_name TEXT, placement_status TEXT,
 specialisation TEXT, work_experience TEXT, salary REAL, payload TEXT NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS upload_history (
 upload_id INTEGER PRIMARY KEY, filename TEXT NOT NULL, uploaded_at TEXT NOT NULL,
 upload_status TEXT NOT NULL, import_mode TEXT NOT NULL, inserted_count INTEGER DEFAULT 0,
 updated_count INTEGER DEFAULT 0, rejected_count INTEGER DEFAULT 0, summary TEXT
);
CREATE TABLE IF NOT EXISTS student_history (
 history_id INTEGER PRIMARY KEY, student_id TEXT NOT NULL, upload_id INTEGER NOT NULL,
 changed_fields TEXT NOT NULL, recorded_at TEXT NOT NULL,
 FOREIGN KEY(student_id) REFERENCES students(student_id),
 FOREIGN KEY(upload_id) REFERENCES upload_history(upload_id)
);
CREATE TABLE IF NOT EXISTS daily_analytics (
 snapshot_id INTEGER PRIMARY KEY, upload_id INTEGER NOT NULL, snapshot_date TEXT NOT NULL,
 total_students INTEGER NOT NULL, placed_students INTEGER NOT NULL,
 unplaced_students INTEGER NOT NULL, placement_rate REAL NOT NULL, average_salary REAL,
 FOREIGN KEY(upload_id) REFERENCES upload_history(upload_id)
);
CREATE TABLE IF NOT EXISTS analytics_reports (
 report_id INTEGER PRIMARY KEY, upload_id INTEGER, generated_at TEXT NOT NULL,
 report_content TEXT NOT NULL, status TEXT NOT NULL,
 FOREIGN KEY(upload_id) REFERENCES upload_history(upload_id)
);
CREATE INDEX IF NOT EXISTS idx_students_status ON students(placement_status);
CREATE INDEX IF NOT EXISTS idx_students_specialisation ON students(specialisation);
"""

@contextmanager
def connect(path=None):
    db_path = Path(path or DATABASE_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def initialize(path=None):
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        columns={r["name"] for r in conn.execute("PRAGMA table_info(students)")}
        if "is_active" not in columns:
            conn.execute("ALTER TABLE students ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        try:
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS student_fts USING fts5(student_id UNINDEXED, student_name, specialisation, tokenize='unicode61')")
        except sqlite3.OperationalError:
            pass

def rows(path=None):
    with connect(path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM students WHERE is_active=1 ORDER BY student_id")]

def frame(path=None):
    import pandas as pd
    return pd.DataFrame([json.loads(r["payload"]) for r in rows(path)])
