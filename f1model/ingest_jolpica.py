"""Download results / qualifying / sprint / laps / pit stops from Jolpica.

Jolpica limits anonymous clients to ~4 req/s burst and ~500 req/hour, so
requests are throttled and every response is cached on disk (re-runs are
free). The ingest is resumable: finished (season, round, table) items are
recorded in ingest_log and skipped.

Usage: python -m f1model.ingest_jolpica [2022 2023 ...] [--laps]
"""
import sys
import time
from datetime import date, datetime, timezone

import requests_cache

from f1model.db import CACHE_DIR, connect

BASE = "https://api.jolpi.ca/ergast/f1"
PAGE = 100
MIN_INTERVAL = 7.4          # seconds between uncached requests (<500/h)
SEASONS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]

session = requests_cache.CachedSession(
    str(CACHE_DIR / "jolpica"), backend="sqlite", expire_after=-1,
    allowable_codes=(200,))
_last = [0.0]


def get(path: str, offset: int = 0) -> dict:
    url = f"{BASE}/{path}.json?limit={PAGE}&offset={offset}"
    # the current season changes after every race: never trust its cached pages
    # (per-round paths like 2026/23/pitstops are final once fetched and stay cached)
    fresh = path in {f"{date.today().year}{x}" for x in ("", "/results", "/sprint", "/qualifying")}
    for attempt in range(8):
        cached = (not fresh) and session.cache.contains(url=url)
        if not cached:
            wait = MIN_INTERVAL - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
        try:
            r = session.get(url, timeout=60, force_refresh=fresh)
        except Exception as e:  # network hiccup
            print(f"  net error {e!r}, retry", flush=True)
            time.sleep(30 * (attempt + 1))
            continue
        if not getattr(r, "from_cache", False):
            _last[0] = time.time()
        if r.status_code == 429:
            print("  429 rate limited, sleeping 120s", flush=True)
            time.sleep(120)
            continue
        r.raise_for_status()
        return r.json()["MRData"]
    raise RuntimeError(f"giving up on {url}")



def get_all(path: str, key: str) -> list:
    """Fetch every page; returns list of Race dicts merged by round."""
    races: dict = {}
    offset = 0
    while True:
        d = get(path, offset)
        for race in d["RaceTable"]["Races"]:
            r = races.setdefault(race["round"], {k: v for k, v in race.items() if k != key})
            r.setdefault(key, []).extend(race.get(key, []))
        offset += PAGE
        if offset >= int(d["total"]):
            return list(races.values())


def ms(t: str | None) -> int | None:
    """'1:39.070' / '39.070' / '+1.234' -> ms."""
    if not t:
        return None
    t = t.lstrip("+")
    parts = t.split(":")
    try:
        secs = float(parts[-1])
        if len(parts) >= 2:
            secs += 60 * int(parts[-2])
        if len(parts) == 3:
            secs += 3600 * int(parts[0])
        return round(secs * 1000)
    except ValueError:
        return None


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def done(con, source, item):
    return con.execute("SELECT 1 FROM ingest_log WHERE source=? AND item=?",
                       (source, item)).fetchone() is not None


def mark(con, source, item, n):
    con.execute("INSERT OR REPLACE INTO ingest_log VALUES (?,?,?,?)",
                (source, item, n, datetime.now(timezone.utc).isoformat()))
    con.commit()


def upsert_driver(con, d):
    con.execute("INSERT OR REPLACE INTO drivers VALUES (?,?,?,?,?,?,?)",
                (d["driverId"], d.get("code"), d.get("permanentNumber"),
                 d.get("givenName"), d.get("familyName"),
                 d.get("dateOfBirth"), d.get("nationality")))


def upsert_constructor(con, c):
    con.execute("INSERT OR REPLACE INTO constructors VALUES (?,?,?)",
                (c["constructorId"], c.get("name"), c.get("nationality")))


def ingest_schedule(con, season):
    d = get(f"{season}")
    for r in d["RaceTable"]["Races"]:
        c = r["Circuit"]
        con.execute("INSERT OR REPLACE INTO circuits VALUES (?,?,?,?,?,?)",
                    (c["circuitId"], c["circuitName"], c["Location"]["locality"],
                     c["Location"]["country"], float(c["Location"]["lat"]),
                     float(c["Location"]["long"])))
        g = lambda k: r.get(k, {}).get("date")
        con.execute("INSERT OR REPLACE INTO races VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (season, int(r["round"]), r["raceName"], c["circuitId"],
                     r["date"], r.get("time"), g("FirstPractice"),
                     g("SecondPractice"), g("ThirdPractice"), g("Qualifying"),
                     g("Sprint"), g("SprintQualifying") or g("SprintShootout"),
                     int("Sprint" in r)))
    con.commit()


def ingest_results(con, season, kind):
    path, key = {"race": (f"{season}/results", "Results"),
                 "sprint": (f"{season}/sprint", "SprintResults")}[kind]
    races = get_all(path, key)
    n = 0
    for race in races:
        for pos_order, x in enumerate(race[key], 1):
            upsert_driver(con, x["Driver"]); upsert_constructor(con, x["Constructor"])
            fl = x.get("FastestLap", {})
            con.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (season, int(race["round"]), kind, x["Driver"]["driverId"],
                         x["Constructor"]["constructorId"], x.get("number"),
                         to_int(x.get("grid")), to_int(x.get("position")),
                         x.get("positionText"), pos_order, float(x.get("points", 0)),
                         to_int(x.get("laps")), x.get("status"),
                         to_int(x.get("Time", {}).get("millis")),
                         to_int(fl.get("rank")), to_int(fl.get("lap")),
                         ms(fl.get("Time", {}).get("time"))))
            n += 1
    con.commit()
    return n


def ingest_quali(con, season):
    races = get_all(f"{season}/qualifying", "QualifyingResults")
    n = 0
    for race in races:
        for x in race["QualifyingResults"]:
            upsert_driver(con, x["Driver"]); upsert_constructor(con, x["Constructor"])
            con.execute("INSERT OR REPLACE INTO qualifying VALUES (?,?,?,?,?,?,?,?,?)",
                        (season, int(race["round"]), x["Driver"]["driverId"],
                         x["Constructor"]["constructorId"], x.get("number"),
                         to_int(x.get("position")), ms(x.get("Q1")),
                         ms(x.get("Q2")), ms(x.get("Q3"))))
            n += 1
    con.commit()
    return n


def ingest_laps(con, season, rnd):
    races = get_all(f"{season}/{rnd}/laps", "Laps")
    rows = []
    for race in races:
        for lap in race["Laps"]:
            for t in lap["Timings"]:
                rows.append((season, rnd, t["driverId"], int(lap["number"]),
                             to_int(t.get("position")), ms(t.get("time"))))
    con.executemany("INSERT OR REPLACE INTO laps VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def ingest_pitstops(con, season, rnd):
    races = get_all(f"{season}/{rnd}/pitstops", "PitStops")
    rows = []
    for race in races:
        for p in race["PitStops"]:
            rows.append((season, rnd, p["driverId"], int(p["stop"]), int(p["lap"]),
                         p.get("time"), ms(p.get("duration"))))
    con.executemany("INSERT OR REPLACE INTO pitstops VALUES (?,?,?,?,?,?,?)", rows)
    return len(rows)


def main(seasons, with_laps=False):
    con = connect()
    today = date.today().isoformat()
    for s in seasons:
        print(f"== {s} schedule/results/quali/sprint", flush=True)
        ingest_schedule(con, s)
        complete = s < date.today().year
        # season-level tables: always refresh the current season
        for name, fn in [("race", lambda: ingest_results(con, s, "race")),
                         ("sprint", lambda: ingest_results(con, s, "sprint")),
                         ("quali", lambda: ingest_quali(con, s))]:
            if complete and done(con, name, str(s)):
                continue
            n = fn()
            print(f"  {name}: {n} rows", flush=True)
            if complete:
                mark(con, name, str(s), n)
    for s in seasons:
        rounds = [r for (r,) in con.execute(
            "SELECT round FROM races WHERE season=? AND date<? ORDER BY round",
            (s, today))]
        for rnd in rounds:
            tables = [("pitstops", ingest_pitstops)]
            if with_laps:  # lap times/positions also come via TracingInsights
                tables.insert(0, ("laps", ingest_laps))
            for name, fn in tables:
                item = f"{s}-{rnd}"
                if done(con, name, item):
                    continue
                n = fn(con, s, rnd)
                con.commit()
                mark(con, name, item, n)
                print(f"  {item} {name}: {n} rows", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    main([int(a) for a in args if a.isdigit()] or SEASONS, with_laps="--laps" in args)
