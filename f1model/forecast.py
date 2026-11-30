"""Forecasts for upcoming races, stored with a timestamp so they can later be
compared with the betting market and the result (Step 7).

forecast = same recipe as the Step 6 backtest's final_pre / final_post:
  context fitted on every race before this one -> 10k simulations ->
  pooled with the baseline (backtest.BLEND).
Stage is 'post' if the grid is known (after qualifying), else 'pre'.
Rain: Open-Meteo forecast when the race is <= 16 days away (max hourly
precipitation probability in the race window - not calibrated against wet
races, since archived forecasts can't be backtested leak-free), otherwise
the circuit's wet-race climatology.

usage: python -m f1model.forecast SEASON ROUND [--pre] [--sims N] [--rain P] [--grid VER=6,HAM=0]
  After qualifying, refresh qualifying first (python -m f1model.ingest_jolpica 2026); the
  grid is then taken from the qualifying order; --grid applies penalties (0 = pit lane).
"""
import json
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from f1model import backtest as B
from f1model import sim as SIM
from f1model import weather as W
from f1model.db import ROOT, connect

FC_LOG = ROOT / "data" / "forecasts" / "forecasts.csv"   # committed source of truth

SCHEMA = """CREATE TABLE IF NOT EXISTS forecasts (
    made_at TEXT, season INT, round INT, stage TEXT, driver_id TEXT, team TEXT,
    grid INT, p_win REAL, p_pod REAL, p_pts REAL, exp_pts REAL, rain_prob REAL,
    rain_source TEXT, dist TEXT,
    PRIMARY KEY (made_at, season, round, stage, driver_id))"""


def rain_for(con, season, rnd):
    races = pd.read_sql_query("SELECT season, round, circuit_id, date FROM races", con)
    day = date.fromisoformat(races[(races.season == season) & (races["round"] == rnd)].date.iloc[0])
    if 0 <= (day - date.today()).days <= 16:
        p = W.race_rain_probability(con, season, rnd)
        if p is not None:
            return p, "open-meteo forecast"
    return B.wet_rate(con, races, season, rnd), "circuit climatology"


def entries_with_grid(con, season, rnd, override=None):
    """Entry list with grid: race results if the race is done, otherwise the
    qualifying classification (as entered: the qualifying entrants replace
    last race's lineup). `override` {driver_id: slot} applies grid penalties /
    pit-lane starts (0 = pit lane); the rest are re-ranked around them."""
    e = SIM.entries_for(con, season, rnd)
    if e.grid.isna().any():
        q = pd.read_sql_query("""SELECT driver_id, constructor_id, position FROM qualifying
            WHERE season=? AND round=? ORDER BY position""", con, params=(season, rnd))
        if len(q):
            e = q.rename(columns={"position": "grid"})[["driver_id", "constructor_id", "grid"]]
    if override:
        g = e.set_index("driver_id").grid.astype(float)
        fixed = {d: v for d, v in override.items() if d in g.index}
        rest = [d for d in g.sort_values().index if d not in fixed]
        slots = [k for k in range(1, len(g) + 1) if k not in fixed.values()]
        new = dict(zip(rest, slots)) | fixed
        e = e.assign(grid=e.driver_id.map(new).astype(int))
    return e.reset_index(drop=True)


def forecast(con, season, rnd, pre=False, n_sims=10000, rain=None, ctx=None, log=True,
             grid_override=None):
    ctx = ctx or SIM.build_context(con, SIM._until_before(con, season, rnd))
    e = entries_with_grid(con, season, rnd, grid_override)
    post = (not pre) and e.grid.notna().all()
    stage = "post" if post else "pre"
    if rain is None:
        rain, src = rain_for(con, season, rnd)
    else:
        src = "given"
    rs = SIM.race_setup(con, ctx, season, rnd, e, grid=e.grid.values if post else None, rain_prob=rain)
    pos = SIM.simulate(ctx, rs, n_sims=n_sims, seed=season * 100 + rnd, return_raw=True)[0]
    N = pos.shape[1]
    M = np.stack([(pos == k).mean(0) for k in range(1, N + 1)], 1)
    res = B.results(con)
    tab = B.grid_table(res, season, rnd)
    if post:
        base = B.baseline_dist(tab, e.grid.values)
    else:
        prev = res[(res.season < season) | ((res.season == season) & (res["round"] < rnd))]
        last = prev[["season", "round"]].drop_duplicates().iloc[-1]
        lr = prev[(prev.season == last.season) & (prev["round"] == last["round"])]
        lr_pos = e.driver_id.map(lr.set_index("driver_id").position_order).fillna(len(e))
        base = B.baseline_dist(tab, lr_pos.rank(method="first").values)
    _, _, how, w, a = B.BLEND[stage]
    X = B.pool(M, base, how, w, a)
    made = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = pd.DataFrame({
        "made_at": made, "season": season, "round": rnd, "stage": stage,
        "driver_id": e.driver_id.values, "team": e.constructor_id.values,
        "grid": e.grid.values if post else None,
        "p_win": X[:, 0], "p_pod": X[:, :3].sum(1), "p_pts": X[:, :B.POINTS_POS].sum(1),
        "exp_pts": X @ SIM.POINTS[:N], "rain_prob": rain, "rain_source": src,
        "dist": [json.dumps(np.round(x, 5).tolist()) for x in X]})
    con.execute(SCHEMA)
    out.to_sql("forecasts", con, if_exists="append", index=False)
    con.commit()
    if log:
        FC_LOG.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(FC_LOG, mode="a", index=False, header=not FC_LOG.exists())
    return out.sort_values("p_win", ascending=False).reset_index(drop=True)


def restore(con):
    """Reload the committed forecast log into the database."""
    con.execute(SCHEMA)
    if not FC_LOG.exists():
        return 0
    t = pd.read_csv(FC_LOG)
    have = set(r[0] for r in con.execute("SELECT DISTINCT made_at FROM forecasts"))
    t = t[~t.made_at.isin(have)]
    t.to_sql("forecasts", con, if_exists="append", index=False)
    con.commit()
    return len(t)


def latest(con, season, rnd, stage=None, before=None):
    """Most recent stored forecast (optionally of a stage / made before a time)."""
    con.execute(SCHEMA)
    q = "SELECT * FROM forecasts WHERE season=? AND round=?"
    p = [season, rnd]
    if stage:
        q += " AND stage=?"; p.append(stage)
    if before:
        q += " AND made_at<=?"; p.append(before)
    f = pd.read_sql_query(q, con, params=p)
    if f.empty:
        return f
    return f[f.made_at == f.made_at.max()].reset_index(drop=True)


def main(a):
    con = connect()
    season, rnd = int(a[0]), int(a[1])
    n = int(a[a.index("--sims") + 1]) if "--sims" in a else 10000
    rain = float(a[a.index("--rain") + 1]) if "--rain" in a else None
    override = None
    if "--grid" in a:                          # e.g. --grid VER=6,HAM=0  (0 = pit lane)
        from f1model.odds import driver_lookup, resolve
        look = driver_lookup(con, season, rnd)
        override = {resolve(look, k): int(v) for k, v in
                    (x.split("=") for x in a[a.index("--grid") + 1].split(","))}
    f = forecast(con, season, rnd, pre="--pre" in a, n_sims=n, rain=rain, grid_override=override)
    name = con.execute("SELECT race_name FROM races WHERE season=? AND round=?", (season, rnd)).fetchone()[0]
    print(f"{season} R{rnd} {name} - {f.stage[0]}-qualifying forecast, made {f.made_at[0]}; "
          f"rain {f.rain_prob[0]:.2f} ({f.rain_source[0]})")
    t = f[["driver_id", "team", "p_win", "p_pod", "p_pts", "exp_pts"]].copy()
    t["fair_win_odds"] = (1 / t.p_win.clip(1e-4)).round(1)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
