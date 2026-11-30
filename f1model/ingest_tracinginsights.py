"""Load TracingInsights FastF1 exports into SQLite.

Source: public GitHub repos github.com/TracingInsights/<year> (FastF1 data
re-published per session). We only check out session-level files (no
per-lap telemetry, no radio); see fetch_repos() for the sparse patterns.

Tables written (all keyed by season, round, session):
  ti_sessions      one row per session (FP1..R), start time, total laps
  ti_laps          one row per driver-lap: time, sectors, tyre, position,
                   track status, pit in/out, deleted, speed traps, weather
  ti_track_status  track status changes (1 clear, 2 yellow, 4 SC,
                   5 red, 6 VSC deployed, 7 VSC ending)
  ti_rcm           race control messages (flags, penalties, incidents)
  ti_weather       weather samples (~1/min) incl. rainfall
  ti_drivers       driver code/number/team per session
  ti_corners_raw   corners.json as text (parsed in Step 2)

Usage: python -m f1model.ingest_tracinginsights [2022 ...]
"""
import json
import subprocess
import sys
from pathlib import Path

from f1model.db import ROOT, connect

EXT = ROOT / "external"
SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
SPARSE = ["/*/*/session_laptimes.json", "/*/*/session_info.json",
          "/*/*/rcm.json", "/*/*/weather.json", "/*/*/drivers.json",
          "/*/*/corners.json"]
SESSION_CODES = {
    "Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3",
    "Qualifying": "Q", "Race": "R", "Sprint": "S",
    "Sprint Shootout": "SQ", "Sprint Qualifying": "SQ",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS ti_sessions (
    season INT, round INT, session TEXT, event_folder TEXT,
    location TEXT, circuit_short TEXT, start_local TEXT, gmt_offset TEXT,
    total_laps INT, n_laps_rows INT, n_drivers INT,
    PRIMARY KEY (season, round, session));
CREATE TABLE IF NOT EXISTS ti_laps (
    season INT, round INT, session TEXT, driver_code TEXT,
    driver_number TEXT, driver_id TEXT, team TEXT, lap INT,
    lap_time REAL, s1 REAL, s2 REAL, s3 REAL,
    compound TEXT, tyre_life REAL, fresh_tyre INT, stint INT,
    position INT, track_status TEXT,
    pit_in_time REAL, pit_out_time REAL,
    lap_start_time REAL, lap_end_time REAL, lap_start_utc TEXT,
    deleted INT, deleted_reason TEXT, is_accurate INT, personal_best INT,
    speed_i1 REAL, speed_i2 REAL, speed_fl REAL, speed_st REAL,
    rainfall INT, air_temp REAL, track_temp REAL, humidity REAL,
    wind_speed REAL,
    PRIMARY KEY (season, round, session, driver_code, lap));
CREATE TABLE IF NOT EXISTS ti_track_status (
    season INT, round INT, session TEXT, t REAL, status TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS ti_rcm (
    season INT, round INT, session TEXT, utc TEXT, lap INT, category TEXT,
    message TEXT, flag TEXT, scope TEXT, sector TEXT, driver_number TEXT,
    status TEXT);
CREATE TABLE IF NOT EXISTS ti_weather (
    season INT, round INT, session TEXT, t REAL, air_temp REAL,
    track_temp REAL, humidity REAL, pressure REAL, rainfall INT,
    wind_dir REAL, wind_speed REAL);
CREATE TABLE IF NOT EXISTS ti_drivers (
    season INT, round INT, session TEXT, driver_code TEXT,
    driver_number TEXT, team TEXT, first_name TEXT, last_name TEXT,
    PRIMARY KEY (season, round, session, driver_code));
CREATE TABLE IF NOT EXISTS ti_corners_raw (
    season INT, round INT, session TEXT, json TEXT,
    PRIMARY KEY (season, round, session));
CREATE INDEX IF NOT EXISTS ix_ti_laps_drv ON ti_laps(driver_id, season, round);
"""


def fetch_repos(seasons):
    """Shallow, blob-less, sparse clone of each season repo (idempotent)."""
    EXT.mkdir(exist_ok=True)
    for y in seasons:
        d = EXT / f"ti{y}"
        env = {"GIT_LFS_SKIP_SMUDGE": "1"}
        run = lambda *a, cwd=d: subprocess.run(a, cwd=cwd, check=True,
                                              env={**__import__("os").environ, **env})
        if not (d / ".git").exists():
            run("git", "clone", "-q", "--depth", "1", "--filter=blob:none",
                "--no-checkout", f"https://github.com/TracingInsights/{y}",
                str(d), cwd=EXT)
        else:
            run("git", "fetch", "-q", "--depth", "1", "origin")
            run("git", "reset", "-q", "--soft", "FETCH_HEAD")
        run("git", "sparse-checkout", "set", "--no-cone", *SPARSE)
        run("git", "read-tree", "-mu", "HEAD")


def nz(v):
    """Archive uses the string 'None' (and NaN) for missing values."""
    if v is None or v == "None" or v == "NaT":
        return None
    if isinstance(v, float) and v != v:
        return None
    return v


def b(v):
    v = nz(v)
    return None if v is None else int(bool(v))


def round_map(con, season):
    """Map Race start date -> Jolpica round (race date can differ by a day
    in local vs UTC, so allow +-1 day)."""
    from datetime import date, timedelta
    m = {}
    for rnd, d in con.execute("SELECT round, date FROM races WHERE season=?", (season,)):
        dd = date.fromisoformat(d)
        for k in (-1, 0, 1):
            m[(dd + timedelta(days=k)).isoformat()] = rnd
    return m


def load_season(con, season):
    base = EXT / f"ti{season}"
    rmap = round_map(con, season)
    if not rmap:
        raise RuntimeError(f"no Jolpica schedule for {season}; run ingest_jolpica first")
    events = sorted(p for p in base.iterdir() if p.is_dir() and "Grand Prix" in p.name)
    unmatched = []
    for ev in events:
        race_info = ev / "Race" / "session_info.json"
        if not race_info.exists():          # e.g. 2018 Australia: no race timing
            race_info = ev / "Qualifying" / "session_info.json"
        if not race_info.exists():
            unmatched.append((ev.name, "no Race/Qualifying folder")); continue
        start = json.load(open(race_info))["session_info"]["StartDate"][:10]
        rnd = rmap.get(start)
        if rnd is None:
            unmatched.append((ev.name, start)); continue
        con.execute("DELETE FROM ti_sessions WHERE season=? AND round=?", (season, rnd))
        for t in ("ti_laps", "ti_track_status", "ti_rcm", "ti_weather",
                  "ti_drivers", "ti_corners_raw"):
            con.execute(f"DELETE FROM {t} WHERE season=? AND round=?", (season, rnd))
        for sdir in sorted(ev.iterdir()):
            code = SESSION_CODES.get(sdir.name)
            if season == 2021 and sdir.name == "Sprint Qualifying":
                code = "S"     # 2021's sprint race was officially "Sprint Qualifying"
            # 2022 repo has stray "Sprint Qualifying" folders that only hold a
            # duplicate of the Sprint laps (no session_info) -> skipped here
            if code is None or not (sdir / "session_laptimes.json").exists() \
                    or not (sdir / "session_info.json").exists():
                continue
            load_session(con, season, rnd, code, ev.name, sdir)
        con.commit()
    return len(events), unmatched


def load_session(con, season, rnd, code, folder, sdir):
    key = (season, rnd, code)
    info = json.load(open(sdir / "session_info.json"))
    si = info.get("session_info", {})
    meet = si.get("Meeting", {})
    L = json.load(open(sdir / "session_laptimes.json"))
    n = len(L["lap"])
    g = lambda k, i: nz(L[k][i]) if k in L else None
    rows = []
    for i in range(n):
        rows.append(key + (
            g("drv", i), g("dNum", i), None, g("team", i), g("lap", i),
            g("time", i), g("s1", i), g("s2", i), g("s3", i),
            g("compound", i), g("life", i), b(g("fresh", i)), g("stint", i),
            g("pos", i), None if g("status", i) is None else str(g("status", i)),
            g("pin", i), g("pout", i), g("lST", i), g("sesT", i), g("lSD", i),
            b(g("del", i)), g("delR", i), b(g("iacc", i)), b(g("pb", i)),
            g("vi1", i), g("vi2", i), g("vfl", i), g("vst", i),
            b(g("wR", i)), g("wAT", i), g("wTT", i), g("wH", i), g("wWS", i)))
    con.executemany(f"INSERT OR REPLACE INTO ti_laps VALUES ({','.join('?'*36)})", rows)

    ts = info.get("track_status") or {}
    con.executemany("INSERT INTO ti_track_status VALUES (?,?,?,?,?,?)",
                    [key + (t, s, m) for t, s, m in zip(ts.get("Time", []),
                     ts.get("Status", []), ts.get("Message", []))])

    if (sdir / "rcm.json").exists():
        R = json.load(open(sdir / "rcm.json"))
        cols = ["time", "lap", "cat", "msg", "flag", "scope", "sector", "dNum", "status"]
        con.executemany("INSERT INTO ti_rcm VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        [key + tuple(nz(R.get(c, [None] * len(R["msg"]))[i]) for c in cols)
                         for i in range(len(R["msg"]))])
    if (sdir / "weather.json").exists():
        W = json.load(open(sdir / "weather.json"))
        cols = ["wT", "wAT", "wTT", "wH", "wP", "wR", "wWD", "wWS"]
        con.executemany("INSERT INTO ti_weather VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [key + tuple(b(W[c][i]) if c == "wR" else nz(W.get(c, [None] * len(W["wT"]))[i])
                                     for c in cols) for i in range(len(W["wT"]))])
    drivers = []
    if (sdir / "drivers.json").exists():
        for d in json.load(open(sdir / "drivers.json")).get("drivers", []):
            drivers.append(key + (d.get("driver"), d.get("dn"), d.get("team"),
                                  d.get("fn"), d.get("ln")))
        con.executemany("INSERT OR REPLACE INTO ti_drivers VALUES (?,?,?,?,?,?,?,?)", drivers)
    if (sdir / "corners.json").exists():
        con.execute("INSERT OR REPLACE INTO ti_corners_raw VALUES (?,?,?,?)",
                    key + ((sdir / "corners.json").read_text(),))
    con.execute("INSERT OR REPLACE INTO ti_sessions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                key + (folder, meet.get("Location"),
                       (meet.get("Circuit") or {}).get("ShortName"),
                       si.get("StartDate"), si.get("GmtOffset"),
                       nz(info.get("total_laps")), n,
                       len({x for x in L["drv"] if nz(x)})))


def link_driver_ids(con):
    """Fill ti_laps.driver_id from Jolpica (season, round, car number);
    fall back to the 3-letter code within the season."""
    con.execute("""
        UPDATE ti_laps SET driver_id = (
          SELECT r.driver_id FROM results r
          WHERE r.season=ti_laps.season AND r.round=ti_laps.round
            AND r.session_type='race' AND r.number=ti_laps.driver_number)
        WHERE driver_id IS NULL""")
    con.execute("""
        UPDATE ti_laps SET driver_id = (
          SELECT d.driver_id FROM results r JOIN drivers d USING(driver_id)
          WHERE r.season=ti_laps.season AND d.code=ti_laps.driver_code
          LIMIT 1)
        WHERE driver_id IS NULL""")
    con.commit()


def flag_data_issues(con):
    """Record known data problems in data_flags so later steps can exclude
    them. Tyre info is not imputed: where the feed drops it, stint numbers
    are usually wrong too (e.g. 2025 Miami laps 1-24)."""
    con.execute("""CREATE TABLE IF NOT EXISTS data_flags (
        season INT, round INT, session TEXT, issue TEXT, detail TEXT)""")
    con.execute("DELETE FROM data_flags WHERE issue IN ('tyre_data_gap','no_driver_code')")
    con.execute("UPDATE ti_laps SET compound=NULL WHERE compound IN ('UNKNOWN','TEST_UNKNOWN')")
    con.execute("""
        INSERT INTO data_flags
        SELECT season, round, session, 'tyre_data_gap',
               SUM(compound IS NULL) || ' of ' || COUNT(*) || ' laps lack compound'
        FROM ti_laps WHERE session IN ('R','S')
        GROUP BY 1,2,3 HAVING SUM(compound IS NULL) > 0.05*COUNT(*)""")
    con.execute("""
        INSERT INTO data_flags
        SELECT season, round, session, 'no_driver_code', COUNT(*) || ' laps'
        FROM ti_laps WHERE driver_code IS NULL GROUP BY 1,2,3""")
    con.commit()


def main(seasons):
    fetch_repos(seasons)
    con = connect()
    con.executescript(SCHEMA)
    for s in seasons:
        n, unmatched = load_season(con, s)
        print(f"{s}: {n} event folders loaded; unmatched: {unmatched or 'none'}", flush=True)
    link_driver_ids(con)
    flag_data_issues(con)
    print("DONE")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or SEASONS)
