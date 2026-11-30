"""SQLite storage. Single database at data/f1.sqlite."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "f1.sqlite"
CACHE_DIR = ROOT / "cache"

SCHEMA = """
CREATE TABLE IF NOT EXISTS circuits (
    circuit_id TEXT PRIMARY KEY, name TEXT, locality TEXT, country TEXT,
    lat REAL, lon REAL);
CREATE TABLE IF NOT EXISTS races (
    season INT, round INT, race_name TEXT, circuit_id TEXT,
    date TEXT, time TEXT,
    fp1_date TEXT, fp2_date TEXT, fp3_date TEXT, quali_date TEXT,
    sprint_date TEXT, sprint_quali_date TEXT, is_sprint_weekend INT,
    PRIMARY KEY (season, round));
CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT PRIMARY KEY, code TEXT, permanent_number TEXT,
    given_name TEXT, family_name TEXT, dob TEXT, nationality TEXT);
CREATE TABLE IF NOT EXISTS constructors (
    constructor_id TEXT PRIMARY KEY, name TEXT, nationality TEXT);
-- session_type: 'race' or 'sprint'
CREATE TABLE IF NOT EXISTS results (
    season INT, round INT, session_type TEXT, driver_id TEXT,
    constructor_id TEXT, number TEXT, grid INT, position INT,
    position_text TEXT, position_order INT, points REAL, laps INT,
    status TEXT, time_ms INT, fastest_lap_rank INT, fastest_lap_no INT,
    fastest_lap_ms INT,
    PRIMARY KEY (season, round, session_type, driver_id));
CREATE TABLE IF NOT EXISTS qualifying (
    season INT, round INT, driver_id TEXT, constructor_id TEXT,
    number TEXT, position INT, q1_ms INT, q2_ms INT, q3_ms INT,
    PRIMARY KEY (season, round, driver_id));
CREATE TABLE IF NOT EXISTS laps (
    season INT, round INT, driver_id TEXT, lap INT, position INT,
    time_ms INT,
    PRIMARY KEY (season, round, driver_id, lap));
CREATE TABLE IF NOT EXISTS pitstops (
    season INT, round INT, driver_id TEXT, stop INT, lap INT,
    time_of_day TEXT, duration_ms INT,
    PRIMARY KEY (season, round, driver_id, stop));
-- bookkeeping so ingests are resumable
CREATE TABLE IF NOT EXISTS ingest_log (
    source TEXT, item TEXT, n_rows INT, fetched_at TEXT,
    PRIMARY KEY (source, item));
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con
