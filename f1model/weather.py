"""Race-day rain probability from Open-Meteo.

forecast:  api.open-meteo.com (up to 16 days ahead) for upcoming races.
archived:  historical-forecast-api.open-meteo.com, i.e. what the forecast
           said (not what happened), so backtests stay leakage-free.
Both hosts must be allowed by the environment (the "f1-prediction" cloud
environment has them). rain_probability() returns None when unreachable;
callers then fall back to a circuit/climate prior.
"""
from datetime import datetime, timedelta

import requests

FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def rain_probability(lat, lon, start_utc: datetime, hours: int = 2, archived=False):
    """Max hourly precipitation probability (0-1) over the race window."""
    day = start_utc.date().isoformat()
    params = {"latitude": lat, "longitude": lon, "timezone": "UTC",
              "hourly": "precipitation_probability,precipitation",
              "start_date": day, "end_date": day}
    try:
        r = requests.get(ARCHIVE if archived else FORECAST, params=params, timeout=30)
        r.raise_for_status()
        h = r.json()["hourly"]
    except Exception:
        return None
    probs = []
    for t, p, mm in zip(h["time"], h.get("precipitation_probability") or [],
                        h.get("precipitation") or []):
        ts = datetime.fromisoformat(t)
        if start_utc - timedelta(hours=1) <= ts <= start_utc + timedelta(hours=hours):
            if p is not None:
                probs.append(p / 100)
            elif mm is not None:            # archive may lack probabilities
                probs.append(min(1.0, mm / 1.0))
    return max(probs) if probs else None


def race_rain_probability(con, season, rnd, archived=False):
    row = con.execute("""SELECT c.lat, c.lon, r.date, COALESCE(r.time,'13:00:00Z')
                         FROM races r JOIN circuits c USING(circuit_id)
                         WHERE season=? AND round=?""", (season, rnd)).fetchone()
    if row is None:
        return None
    lat, lon, d, t = row
    start = datetime.fromisoformat(f"{d}T{t.rstrip('Z')}")
    return rain_probability(lat, lon, start, archived=archived)
