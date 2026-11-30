"""Step 5 diagnostic: why does the simulated pole-sitter win too rarely?

Real vs simulated (after qualifying) for a set of races:
  P(pole leads after lap 1), P(win | led lap 1), P(win | pole),
  gap leader -> P2 at the end of lap 1 and after lap 5,
  P(lap-1 leader still leads after lap 10).
Simulations use one context (mechanics check, not leakage-free).

usage: python -m scripts.diag_lap1 [until_season until_round] [seasons...]
"""
import sys

import numpy as np
import pandas as pd

from f1model import sim as SIM
from f1model.db import connect


def real_stats(con, seasons):
    res = pd.read_sql_query(f"""SELECT season, round, driver_id, grid, position_order
        FROM results WHERE session_type='race' AND season IN ({",".join(map(str, seasons))})""", con)
    laps = pd.read_sql_query(f"""SELECT season, round, driver_id, lap, position, lap_end_time
        FROM ti_laps WHERE session='R' AND lap IN (1, 5, 10) AND position IS NOT NULL
        AND season IN ({",".join(map(str, seasons))})""", con)
    wet = SIM.P.wet_sessions(con)
    out = []
    for (s, r), g in res.groupby(["season", "round"]):
        if (s, r, "R") in wet:
            continue
        l = laps[(laps.season == s) & (laps["round"] == r)]
        l1 = l[l.lap == 1].sort_values("position")
        if len(l1) < 10:
            continue
        pole = g[g.grid == 1].driver_id
        win = g[g.position_order == 1].driver_id.iloc[0]
        lead1 = l1.driver_id.iloc[0]
        row = dict(season=s, round=r, pole_leads1=(len(pole) and pole.iloc[0] == lead1),
                   win_led1=(win == lead1), win_pole=(len(pole) and pole.iloc[0] == win),
                   gap1=l1.lap_end_time.iloc[1] - l1.lap_end_time.iloc[0])
        for k in (5, 10):
            lk = l[l.lap == k].sort_values("position")
            if len(lk) >= 2:
                row[f"gap{k}"] = lk.lap_end_time.iloc[1] - lk.lap_end_time.iloc[0]
                row[f"lead{k}_same"] = lk.driver_id.iloc[0] == lead1
        out.append(row)
    return pd.DataFrame(out)


def sim_stats(con, ctx, races, n_sims=2000):
    out = []
    for s, r in races:
        e = SIM.entries_for(con, s, r)
        if e.grid.isna().any():
            continue
        rs = SIM.race_setup(con, ctx, s, r, e, grid=e.grid.values)
        rec = SIM.simulate(ctx, rs, n_sims=n_sims, seed=1, return_raw=True)
        pos, order1, trace = rec[0], rec[6], rec[7] if len(rec) > 7 else None
        g = np.asarray(rs.grid)
        pole = np.flatnonzero(g == 1)
        lead1 = order1.argmin(axis=1)
        win = pos.argmin(axis=1)
        row = dict(season=s, round=r,
                   pole_leads1=(lead1 == pole[0]).mean() if len(pole) else np.nan,
                   win_led1=(win == lead1).mean(),
                   win_pole=(win == pole[0]).mean() if len(pole) else np.nan)
        if trace is not None:
            for k, v in trace.items():
                row[k] = np.nanmean(v)
        out.append(row)
    return pd.DataFrame(out)


def main():
    a = [int(x) for x in sys.argv[1:]]
    until = (a[0], a[1]) if len(a) >= 2 else (2026, 21)
    seasons = a[2:] or [2025, 2026]
    con = connect()
    real = real_stats(con, seasons)
    print("REAL (dry races)", len(real))
    print(real.drop(columns=["season", "round"]).mean(numeric_only=True).round(3).to_string())
    print("  median gap1 %.2f  gap5 %.2f" % (real.gap1.median(), real.gap5.median()))
    ctx = SIM.build_context(con, until, verbose=True)
    races = list(zip(real.season, real["round"]))
    races = [x for x in races if x <= until]
    sm = sim_stats(con, ctx, races)
    print("SIM", len(sm))
    print(sm.drop(columns=["season", "round"]).mean(numeric_only=True).round(3).to_string())
    m = real.merge(sm, on=["season", "round"], suffixes=("_real", "_sim"))
    m.to_csv("data/diag_lap1.csv", index=False)


if __name__ == "__main__":
    main()
