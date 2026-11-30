"""Does this weekend's practice tell us anything the model doesn't already know?

For every race with a cached walk-forward context (fitted on earlier races):
  practice surprise (per driver) = best clean FP lap (each session, % vs
      the session) minus the quali model's prediction, demeaned; averaged
      over the weekend's dry practice sessions.
  quali surprise  = the same for the actual qualifying (sim.quali_surprise).
  race surprise   = clean-air race pace (Step 3 race obs) minus the race
      model's prediction, demeaned.
Reports the regression slope (how much of the practice surprise carries
over) and correlation for quali and race, by season.

usage: python -m scripts.practice_signal
"""
import numpy as np
import pandas as pd

from f1model import pace as P
from f1model import sim as SIM
from f1model.db import connect
from scripts.build_contexts import OUT, load


def fp_best(con):
    l = pd.read_sql_query("""SELECT season, round, session, driver_id, MIN(lap_time) best, COUNT(*) n
        FROM ti_laps WHERE session IN ('FP1','FP2','FP3') AND lap_time IS NOT NULL
          AND COALESCE(deleted,0)=0 AND pit_in_time IS NULL AND pit_out_time IS NULL
          AND driver_id IS NOT NULL
        GROUP BY 1,2,3,4 HAVING n >= 3""", con)
    wet = P.wet_sessions(con)
    l = l[[(s, r, x) not in wet for s, r, x in zip(l.season, l["round"], l.session)]]
    l["y"] = 100 * np.log(l.best)
    # drop slow outliers (no push lap) within each session
    l = l[l.y - l.groupby(["season", "round", "session"]).y.transform("median") < 2.5]
    return l


def practice_surprise(fp, ctx, s, r, e):
    rows = pd.DataFrame({"season": s, "round": r, "driver_id": e.driver_id, "constructor_id": e.constructor_id})
    pred = P.predict(ctx.fq, rows).set_index("driver_id").pred
    g = fp[(fp.season == s) & (fp["round"] == r) & fp.driver_id.isin(pred.index)].copy()
    if g.empty:
        return None
    g["d"] = g.y - g.driver_id.map(pred)
    g["d"] = g.d - g.groupby("session").d.transform("median")
    g = g[g.d.abs() < 2.0]
    ps = g.groupby("driver_id").d.mean()
    return (ps - ps.mean()).reindex(e.driver_id.values)


def main():
    con = connect()
    fp = fp_best(con)
    robs = P.build_race_obs(con)
    robs = robs[robs.session == "R"]
    rows = []
    for p in sorted(OUT.glob("*.pkl")):
        s, r = map(int, p.stem.split("_"))
        ctx = load(s, r)
        e = SIM.entries_for(con, s, r)
        ps = practice_surprise(fp, ctx, s, r, e)
        if ps is None:
            continue
        qs = SIM.quali_surprise(con, ctx.fq, s, r, list(e.driver_id), list(e.constructor_id))
        rr = robs[(robs.season == s) & (robs["round"] == r)]
        rpred = P.predict(ctx.fr, e.assign(season=s, round=r)).set_index("driver_id").pred
        rs = (rr.set_index("driver_id").y - rpred).dropna()
        rs = (rs - rs.mean()).reindex(e.driver_id.values)
        for d, a, b, c in zip(e.driver_id, ps.values, (qs.values if qs is not None else [np.nan] * len(e)),
                              rs.values):
            rows.append((s, r, d, a, b, c))
    d = pd.DataFrame(rows, columns=["season", "round", "driver", "fp", "quali", "race"])
    d.to_csv("data/practice_signal.csv", index=False)

    def fit(x, y):
        m = x.notna() & y.notna()
        x, y = x[m], y[m]
        b = (x * y).sum() / (x * x).sum()
        return b, np.corrcoef(x, y)[0, 1], len(x)
    print("slope / corr / n of the surprise vs practice surprise (all vs predicted, % pace)")
    for lab, g in [("all", d)] + [(str(s), g) for s, g in d.groupby("season")]:
        bq, cq, nq = fit(g.fp, g.quali)
        br, cr, nr = fit(g.fp, g.race)
        print(f"  {lab:5s} quali: slope {bq:.2f} corr {cq:.2f} (n {nq})   race: slope {br:.2f} corr {cr:.2f} (n {nr})")
    # does practice add to quali for race pace (after quali is known)?
    m = d[["fp", "quali", "race"]].dropna()
    X = m[["fp", "quali"]].values
    coef = np.linalg.lstsq(X, m.race.values, rcond=None)[0]
    print(f"  race ~ fp + quali: fp {coef[0]:.2f}, quali {coef[1]:.2f} (n {len(m)})")


if __name__ == "__main__":
    main()
